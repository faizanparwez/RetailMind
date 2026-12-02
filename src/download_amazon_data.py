
import csv
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "amazon_polarity"

TRAIN_PER_CLASS = 2500
TEST_PER_CLASS = 500

def export_split(split, filename, per_class, seed):
    rows = []

    for label in [0, 1]:
        class_data = (
            split
            .filter(lambda row: row["label"] == label)
            .shuffle(seed=seed)
            .select(range(per_class))
        )

        rows.extend(class_data)

    # Shuffle the combined balanced sample.
    import random
    random.Random(seed).shuffle(rows)

    path = OUTPUT_DIR / filename

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["label", "title", "content"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} reviews to {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Amazon Polarity dataset...")
    dataset = load_dataset("fancyzhx/amazon_polarity")

    print("\nPreparing training sample...")
    export_split(
        dataset["train"],
        "train.csv",
        TRAIN_PER_CLASS,
        42
    )

    print("\nPreparing test sample...")
    export_split(
        dataset["test"],
        "test.csv",
        TEST_PER_CLASS,
        43
    )

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
