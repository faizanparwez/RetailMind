"""
RetailMind AI — Day 12: Classical NLP & Sentiment Analysis

Libraries:
    - scikit-learn
    - NLTK
    - Python standard library

Expected dataset files:
    data/amazon_polarity/train.csv
    data/amazon_polarity/test.csv

Each CSV must contain:
    label,title,content

Amazon Polarity labels:
    0 = negative
    1 = positive

Run from the RetailMind repository root:
    python src/day12_classical_nlp.py

Optional smaller/faster experiment:
    python src/day12_classical_nlp.py --max-train 50000 --max-test 10000

The script:
    1. Loads Amazon review CSV files.
    2. Cleans/tokenizes text using NLTK.
    3. Converts text to TF-IDF features.
    4. Trains Logistic Regression.
    5. Evaluates sentiment classification.
    6. Extracts informative positive and negative terms.
    7. Saves the fitted pipeline for later use by Day 13 (BERT comparison).
"""

import argparse
import csv
import pickle
import random
import re
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TreebankWordTokenizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "amazon_polarity"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "day12"

MODEL_PATH = MODEL_DIR / "day12_classical_sentiment.pkl"
METRICS_PATH = OUTPUT_DIR / "evaluation_metrics.txt"
TERMS_PATH = OUTPUT_DIR / "informative_terms.txt"

RANDOM_SEED = 42
LABEL_NAMES = ["negative", "positive"]

# TreebankWordTokenizer does not require downloading the Punkt tokenizer.
TOKENIZER = TreebankWordTokenizer()
STOP_WORDS = None


def prepare_nltk():
    """Ensure the NLTK English stopword corpus is available."""
    global STOP_WORDS

    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        print("Downloading NLTK English stopwords...")
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(stopwords.words("english"))

    # Preserve negation because it is important for sentiment:
    # "not good" and "good" should not become equivalent.
    STOP_WORDS.difference_update({"no", "nor", "not", "never"})


def clean_text(text):
    """
    Normalize and tokenize a review.
    - lowercase
    - remove URLs and HTML tags
    - remove non-letter noise
    - tokenize with NLTK
    - remove English stopwords while retaining negation
    """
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


def read_reviews(csv_path, limit=None, seed=RANDOM_SEED):
    """
    Read review rows from CSV.

    If limit is set, use deterministic reservoir sampling rather than taking
    only the first rows. This reduces the risk of sampling a label-ordered file.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}\n"
            "Put train.csv and test.csv in data/amazon_polarity/."
        )

    rng = random.Random(seed)
    reservoirs = {0: [], 1: []}
    seen = Counter()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"label", "title", "content"}
        columns = set(reader.fieldnames or [])
        if not required.issubset(columns):
            raise ValueError(
                f"{csv_path.name} must contain columns label,title,content. "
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
            review = (title + ". " + content).strip(". ")
            if not review:
                continue

            if limit is None:
                reservoirs[label].append((review, label))
            else:
                # Keep approximately half the requested sample per class.
                class_limit = max(1, limit // 2)
                seen[label] += 1
                bucket = reservoirs[label]
                if len(bucket) < class_limit:
                    bucket.append((review, label))
                else:
                    replacement = rng.randint(1, seen[label])
                    if replacement <= class_limit:
                        bucket[replacement - 1] = (review, label)

    rows = reservoirs[0] + reservoirs[1]
    rng.shuffle(rows)

    if not rows:
        raise ValueError(f"No valid reviews found in {csv_path}")

    return rows


def make_pipeline():
    """Build a reproducible NLTK + TF-IDF + Logistic Regression pipeline."""
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=clean_text,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
        dtype=float,
    )

    classifier = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_SEED,
        solver="liblinear",
    )

    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])


def get_informative_terms(pipeline, top_n=20):
    """
    For binary Logistic Regression, positive coefficients indicate evidence
    for class 1 (positive), and negative coefficients indicate class 0.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    positive_indices = coefficients.argsort()[-top_n:][::-1]
    negative_indices = coefficients.argsort()[:top_n]

    positive_terms = [
        (feature_names[index], float(coefficients[index]))
        for index in positive_indices
    ]
    negative_terms = [
        (feature_names[index], float(coefficients[index]))
        for index in negative_indices
    ]
    return positive_terms, negative_terms


def save_informative_terms(path, positive_terms, negative_terms):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write("MOST INFORMATIVE TERMS FOR POSITIVE SENTIMENT\n")
        file.write("=" * 55 + "\n")
        for term, score in positive_terms:
            file.write(f"{term:<30} coefficient: {score:.4f}\n")

        file.write("\nMOST INFORMATIVE TERMS FOR NEGATIVE SENTIMENT\n")
        file.write("=" * 55 + "\n")
        for term, score in negative_terms:
            file.write(f"{term:<30} coefficient: {score:.4f}\n")


def save_metrics(path, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average="binary",
        zero_division=0,
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write("DAY 12 — CLASSICAL SENTIMENT BASELINE\n")
        file.write("=" * 48 + "\n")
        file.write(f"Accuracy:  {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f} (positive class)\n")
        file.write(f"Recall:    {recall:.4f} (positive class)\n")
        file.write(f"F1-score:  {f1:.4f} (positive class)\n\n")
        file.write("Classification report:\n")
        file.write(report)
        file.write("\nConfusion matrix (rows=true, columns=predicted):\n")
        file.write(str(matrix))
        file.write("\n")

    return accuracy, precision, recall, f1, matrix, report


def predict_review(pipeline, review_text):
    """Predict sentiment for one new review using the saved pipeline."""
    prediction = int(pipeline.predict([review_text])[0])
    probabilities = pipeline.predict_proba([review_text])[0]
    return {
        "sentiment": LABEL_NAMES[prediction],
        "negative_probability": float(probabilities[0]),
        "positive_probability": float(probabilities[1]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="RetailMind Day 12 — classical NLP sentiment baseline"
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=50000,
        help="Maximum reviews sampled from train.csv; 0 means all",
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=10000,
        help="Maximum reviews sampled from test.csv; 0 means all",
    )
    parser.add_argument(
        "--top-terms",
        type=int,
        default=20,
        help="Number of informative terms to save for each sentiment",
    )
    args = parser.parse_args()

    if args.max_train < 0 or args.max_test < 0 or args.top_terms < 1:
        parser.error("Sample limits cannot be negative and top-terms must be positive")

    print("RetailMind AI — Day 12: Classical NLP & Sentiment Analysis")
    prepare_nltk()

    train_limit = args.max_train or None
    test_limit = args.max_test or None

    train_rows = read_reviews(
        DATA_DIR / "train.csv",
        limit=train_limit,
        seed=RANDOM_SEED,
    )
    test_rows = read_reviews(
        DATA_DIR / "test.csv",
        limit=test_limit,
        seed=RANDOM_SEED + 1,
    )

    X_train = [row[0] for row in train_rows]
    y_train = [row[1] for row in train_rows]
    X_test = [row[0] for row in test_rows]
    y_test = [row[1] for row in test_rows]

    print(f"\nTraining reviews: {len(X_train):,}")
    print(f"Test reviews:     {len(X_test):,}")
    print(f"Training labels:  {dict(Counter(y_train))}")
    print(f"Test labels:      {dict(Counter(y_test))}")

    print("\nBuilding TF-IDF + Logistic Regression pipeline...")
    pipeline = make_pipeline()

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Predicting test reviews...")
    y_pred = pipeline.predict(X_test)

    accuracy, precision, recall, f1, matrix, report = save_metrics(
        METRICS_PATH,
        y_test,
        y_pred,
    )

    print("\nEvaluation results")
    print("-" * 48)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (positive class)")
    print(f"Recall:    {recall:.4f} (positive class)")
    print(f"F1-score:  {f1:.4f} (positive class)")
    print("\nClassification report:")
    print(report)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)

    positive_terms, negative_terms = get_informative_terms(
        pipeline,
        top_n=args.top_terms,
    )
    save_informative_terms(
        TERMS_PATH,
        positive_terms,
        negative_terms,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(
            {
                "pipeline": pipeline,
                "label_names": LABEL_NAMES,
                "model_type": "TF-IDF + Logistic Regression",
            },
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print("\nMost informative positive terms:")
    print(", ".join(term for term, _ in positive_terms[:10]))
    print("\nMost informative negative terms:")
    print(", ".join(term for term, _ in negative_terms[:10]))

    example = predict_review(
        pipeline,
        "The product arrived quickly and works really well.",
    )
    print("\nExample prediction:")
    print(example)

    print("\nSaved artifacts:")
    print(f"  Model:             {MODEL_PATH}")
    print(f"  Evaluation:        {METRICS_PATH}")
    print(f"  Informative terms: {TERMS_PATH}")
    print("\nDay 12 completed successfully.")
    print("The saved TF-IDF + Logistic Regression baseline can be compared")
    print("with the BERT model in Day 13.")


if __name__ == "__main__":
    main()
