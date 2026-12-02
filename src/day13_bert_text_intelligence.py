"""
RetailMind AI — Day 13: Transformers & BERT — Text Intelligence

Tasks:
1. Fine-tune BERT for Amazon review sentiment classification.
2. Compare BERT with the saved Day 12 TF-IDF + Logistic Regression model
   on the exact same held-out review rows.
3. Reframe reviews as weakly-labelled support tickets and fine-tune a
   separate BERT classifier for five routing categories.

Libraries:
- Hugging Face Transformers
- PyTorch (Transformers' training/inference backend)
- Python standard library

Expected data:
    data/amazon_polarity/train.csv
    data/amazon_polarity/test.csv

CSV columns: label,title,content
Amazon Polarity labels: 0=negative, 1=positive

Run from the RetailMind repository root:
    python src/day13_bert_text_intelligence.py

Optional:
    python src/day13_bert_text_intelligence.py --task sentiment
    python src/day13_bert_text_intelligence.py --task tickets
    python src/day13_bert_text_intelligence.py --epochs 1 --batch-size 8
    python src/day13_bert_text_intelligence.py --max-train 1000 --max-test 300

Use --max-train 0 --max-test 0 to load every row in the CSV files.
The default is all rows so the current 5,000/1,000 dataset is used in full.

Ticket labels are keyword-derived weak labels, not human-verified support
annotations. Their evaluation measures consistency with the rules, not true
real-world ticket-routing quality.
"""

import argparse
import csv
import json
import pickle
import random
import re
import time
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TreebankWordTokenizer

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "amazon_polarity"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "day13"
DAY12_BASELINE_PATH = MODEL_DIR / "day12_classical_sentiment.pkl"

MODEL_NAME = "bert-base-uncased"
DEFAULT_MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 2
DEFAULT_LEARNING_RATE = 2e-5
SEED = 42

# These three Day 12 preprocessing globals/functions are retained so Python
# can unpickle the saved pipeline, whose TF-IDF preprocessor references
# __main__.clean_text from the Day 12 training script.
TOKENIZER = TreebankWordTokenizer()
STOP_WORDS = None


def prepare_day12_nltk():
    global STOP_WORDS
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        print("Downloading NLTK English stopwords for the Day 12 baseline...")
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(stopwords.words("english"))
    STOP_WORDS.difference_update({"no", "nor", "not", "never"})


def clean_text(text):
    """Exact Day 12 text preprocessor, required when loading its pickle."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = TOKENIZER.tokenize(text)
    tokens = [
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
    return " ".join(tokens)


SENTIMENT_LABELS = {0: "negative", 1: "positive"}
TICKET_LABELS = {
    0: "delivery",
    1: "refund_return",
    2: "product_quality",
    3: "account_payment",
    4: "general_support",
}

TICKET_RULES = [
    ("delivery", [
        "delivery", "delivered", "shipping", "shipment", "arrived",
        "late", "tracking", "courier", "package", "parcel",
    ]),
    ("refund_return", [
        "refund", "return", "replacement", "exchange", "money back",
        "returning", "cancelled", "cancellation",
    ]),
    ("product_quality", [
        "broken", "defective", "damaged", "quality", "poor quality",
        "not working", "stopped working", "faulty", "warranty",
    ]),
    ("account_payment", [
        "payment", "charged", "charge", "billing", "bill", "account",
        "subscription", "invoice", "credit card", "payment method",
    ]),
]


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_amazon_csv(path, limit=None):
    """Read the same title + content text format used by Day 12."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Place train.csv and test.csv in data/amazon_polarity/."
        )

    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"label", "title", "content"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"{path.name} must contain label,title,content. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            try:
                label = int(row["label"])
            except (TypeError, ValueError):
                continue
            if label not in (0, 1):
                continue

            title = (row.get("title") or "").strip()
            content = (row.get("content") or "").strip()
            text = (title + ". " + content).strip(". ")
            if not text:
                continue

            rows.append({"text": text, "label": label})
            if limit is not None and len(rows) >= limit:
                break

    if not rows:
        raise ValueError(f"No valid examples were read from {path}")
    return rows


def infer_ticket_label(text):
    normalized = re.sub(r"\s+", " ", text.lower())
    for label, keywords in TICKET_RULES:
        if any(keyword in normalized for keyword in keywords):
            return label
    return "general_support"


def make_ticket_examples(rows):
    examples = []
    name_to_id = {name: idx for idx, name in TICKET_LABELS.items()}
    for row in rows:
        ticket_text = "Customer support request about a product: " + row["text"]
        label_name = infer_ticket_label(row["text"])
        examples.append({"text": ticket_text, "label": name_to_id[label_name]})
    return examples


class TextClassificationDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(row["label"], dtype=torch.long)
        return item


def calculate_metrics(y_true, y_pred, label_names):
    total = len(y_true)
    if total == 0:
        return {}

    correct = sum(a == b for a, b in zip(y_true, y_pred))
    per_class = {}
    precisions, recalls, f1s = [], [], []

    for class_id, class_name in enumerate(label_names):
        tp = sum(a == class_id and p == class_id for a, p in zip(y_true, y_pred))
        fp = sum(a != class_id and p == class_id for a, p in zip(y_true, y_pred))
        fn = sum(a == class_id and p != class_id for a, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = sum(a == class_id for a in y_true)
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": round(correct / total, 4),
        "macro_precision": round(sum(precisions) / len(precisions), 4),
        "macro_recall": round(sum(recalls) / len(recalls), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "total_examples": total,
    }


def evaluate(model, data_loader, device, label_names):
    model.eval()
    all_true, all_pred = [], []
    start = time.perf_counter()

    with torch.no_grad():
        for batch in data_loader:
            labels = batch["labels"].to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(predictions.cpu().tolist())

    elapsed = time.perf_counter() - start
    metrics = calculate_metrics(all_true, all_pred, label_names)
    metrics["inference_seconds"] = round(elapsed, 3)
    return metrics


def train_model(task_name, train_rows, test_rows, label_names,
                model_output_dir, args, device):
    print(f"\n{'=' * 68}\nTraining BERT — {task_name}")
    print(f"Training examples: {len(train_rows):,}")
    print(f"Test examples:     {len(test_rows):,}")
    print(f"Device: {device}\n{'=' * 68}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
    )
    model.to(device)

    train_dataset = TextClassificationDataset(train_rows, tokenizer, args.max_length)
    test_dataset = TextClassificationDataset(test_rows, tokenizer, args.max_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    training_start = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch + 1}/{args.epochs} "
                    f"| Step {step}/{len(train_loader)} "
                    f"| Loss {loss.item():.4f}"
                )

        average_loss = total_loss / max(len(train_loader), 1)
        history.append({
            "epoch": epoch + 1,
            "average_training_loss": round(average_loss, 4),
        })
        print(f"Epoch {epoch + 1} average loss: {average_loss:.4f}")

    training_seconds = time.perf_counter() - training_start
    metrics = evaluate(model, test_loader, device, label_names)

    model_output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)

    result = {
        "task": task_name,
        "base_model": MODEL_NAME,
        "training_examples": len(train_rows),
        "test_examples": len(test_rows),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "training_seconds": round(training_seconds, 3),
        "training_history": history,
        "evaluation": metrics,
    }
    print("\nEvaluation:")
    print(json.dumps(metrics, indent=2))
    return result


def evaluate_day12_baseline(test_rows):
    """Load the Day 12 pickle and score its pipeline on these exact test rows."""
    if not DAY12_BASELINE_PATH.exists():
        print(
            "\nWARNING: Day 12 baseline artifact was not found at "
            f"{DAY12_BASELINE_PATH}. BERT will still train, but comparison "
            "will be skipped."
        )
        return None

    prepare_day12_nltk()
    with DAY12_BASELINE_PATH.open("rb") as file:
        saved = pickle.load(file)
    pipeline = saved["pipeline"] if isinstance(saved, dict) else saved

    texts = [row["text"] for row in test_rows]
    y_true = [row["label"] for row in test_rows]
    start = time.perf_counter()
    predictions = pipeline.predict(texts)
    inference_seconds = time.perf_counter() - start
    metrics = calculate_metrics(y_true, [int(x) for x in predictions], ["negative", "positive"])
    metrics["inference_seconds"] = round(inference_seconds, 3)
    metrics["model"] = "Day 12 TF-IDF + Logistic Regression"
    return metrics


def predict_sentiment(review_text, model_dir=None, device=None):
    """Reusable inference helper for the saved Day 13 BERT sentiment model."""
    model_dir = Path(model_dir) if model_dir else MODEL_DIR / "day13_bert_sentiment"
    if not model_dir.exists():
        raise FileNotFoundError(f"Trained BERT sentiment model not found: {model_dir}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    encoded = tokenizer(
        review_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=DEFAULT_MAX_LENGTH,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=1)[0]
    predicted_id = int(torch.argmax(probabilities).item())
    return {
        "sentiment": SENTIMENT_LABELS[predicted_id],
        "negative_probability": round(float(probabilities[0].item()), 6),
        "positive_probability": round(float(probabilities[1].item()), 6),
    }


def print_class_distribution(rows, label_names, title):
    counts = Counter(row["label"] for row in rows)
    print(f"\n{title}")
    for class_id, class_name in enumerate(label_names):
        print(f"  {class_name}: {counts.get(class_id, 0):,}")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="RetailMind Day 13 — BERT text intelligence"
    )
    parser.add_argument("--task", choices=["both", "sentiment", "tickets"], default="both")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-train", type=int, default=0,
                        help="Maximum source train rows; 0 means all (default: all)")
    parser.add_argument("--max-test", type=int, default=0,
                        help="Maximum source test rows; 0 means all (default: all)")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        parser.error("epochs, batch-size and max-length must be positive")
    if args.max_train < 0 or args.max_test < 0:
        parser.error("max-train and max-test cannot be negative")

    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("RetailMind AI — Day 13: Transformers & BERT")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("NOTE: BERT fine-tuning on CPU can take a considerable amount of time.")
    print("First run downloads bert-base-uncased model files from Hugging Face.")

    train_limit = args.max_train or None
    test_limit = args.max_test or None
    source_train = read_amazon_csv(DATA_DIR / "train.csv", train_limit)
    source_test = read_amazon_csv(DATA_DIR / "test.csv", test_limit)
    print(f"\nSource training reviews: {len(source_train):,}")
    print(f"Source test reviews:     {len(source_test):,}")

    results = {}
    comparison = {}

    if args.task in ("both", "sentiment"):
        sentiment_names = ["negative", "positive"]
        print_class_distribution(source_train, sentiment_names, "Sentiment training distribution")

        # Baseline and BERT are both evaluated on this exact same test_rows list.
        baseline_metrics = evaluate_day12_baseline(source_test)
        bert_result = train_model(
            "Amazon review sentiment",
            source_train,
            source_test,
            sentiment_names,
            MODEL_DIR / "day13_bert_sentiment",
            args,
            device,
        )
        results["sentiment"] = bert_result
        comparison["day12_tfidf_logistic_regression"] = baseline_metrics
        comparison["day13_bert"] = bert_result["evaluation"]

        if baseline_metrics is not None:
            comparison["bert_minus_day12"] = {
                metric: round(
                    bert_result["evaluation"][metric] - baseline_metrics[metric], 4
                )
                for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
            }
            print("\nDay 12 vs Day 13 sentiment comparison:")
            print(json.dumps(comparison, indent=2))

        try:
            example = predict_sentiment(
                "The product arrived quickly and works really well."
            )
            print("\nExample Day 13 BERT prediction:")
            print(example)
        except Exception as error:
            print(f"Could not run the example prediction: {error}")

    if args.task in ("both", "tickets"):
        ticket_train = make_ticket_examples(source_train)
        ticket_test = make_ticket_examples(source_test)
        ticket_names = list(TICKET_LABELS.values())
        print_class_distribution(ticket_train, ticket_names, "Weak ticket-label training distribution")
        print_class_distribution(ticket_test, ticket_names, "Weak ticket-label test distribution")
        print(
            "\nTicket labels are inferred from keywords. These scores are a "
            "prototype check against weak labels, not a human-labelled benchmark."
        )
        results["ticket_routing"] = train_model(
            "Support-ticket routing (weakly labelled)",
            ticket_train,
            ticket_test,
            ticket_names,
            MODEL_DIR / "day13_bert_ticket_router",
            args,
            device,
        )

    save_json(OUTPUT_DIR / "evaluation_results.json", results)
    if comparison:
        save_json(OUTPUT_DIR / "model_comparison.json", comparison)
    save_json(
        OUTPUT_DIR / "label_definitions.json",
        {
            "sentiment": SENTIMENT_LABELS,
            "ticket_routing": TICKET_LABELS,
            "ticket_labeling_method": "Keyword-based weak supervision applied to Amazon review text",
        },
    )

    print("\nDay 13 training completed.")
    print(f"Models saved under: {MODEL_DIR}")
    print(f"Evaluation saved to: {OUTPUT_DIR / 'evaluation_results.json'}")
    if comparison:
        print(f"Comparison saved to: {OUTPUT_DIR / 'model_comparison.json'}")
    print("Day 12 files and models were not modified.")


if __name__ == "__main__":
    main()
