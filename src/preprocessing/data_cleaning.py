
import pandas as pd
from pathlib import Path

from config import (
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE,
    OUTPUT_DIR
)

# Create output directory
PROCESSED_DIR = OUTPUT_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_and_clean_data(file_path, split_name):
    print(f"\nProcessing {split_name} dataset...")

    # Load original dataset
    df = pd.read_parquet(file_path)

    print("Original rows:", len(df))

    # Keep only human-written and AI-generated text
    df = df[df["text_type"].isin(
        ["human_written", "ai_generated"]
    )].copy()

    # Convert labels into binary values
    df["label"] = df["text_type"].map({
        "human_written": 0,
        "ai_generated": 1
    })

    # Remove missing or empty text
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    # Remove exact duplicate texts within this split
    df = df.drop_duplicates(subset=["text"]).copy()

    # Keep only required columns for the detector
    cleaned_df = df[["text", "label"]].copy()

    # Save processed dataset
    output_file = PROCESSED_DIR / f"{split_name}.parquet"
    cleaned_df.to_parquet(output_file, index=False)

    print("Cleaned rows:", len(cleaned_df))
    print("Human-written:", (cleaned_df["label"] == 0).sum())
    print("AI-generated:", (cleaned_df["label"] == 1).sum())
    print("Saved to:", output_file)

    return cleaned_df


def main():
    train_df = load_and_clean_data(TRAIN_FILE, "train")
    val_df = load_and_clean_data(VALIDATION_FILE, "validation")
    test_df = load_and_clean_data(TEST_FILE, "test")

    # Check for overlap between splits
    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])

    print("\n========== DATA LEAKAGE CHECK ==========")
    print("Train-Val overlap:", len(train_texts & val_texts))
    print("Train-Test overlap:", len(train_texts & test_texts))
    print("Val-Test overlap:", len(val_texts & test_texts))

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
