
import re
import numpy as np
import pandas as pd
from pathlib import Path

from config import OUTPUT_DIR


# --------------------------------------------------
# 1. English stopwords
# --------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am",
    "be", "been", "being", "to", "of", "in", "on", "at",
    "for", "from", "by", "with", "about", "as", "and",
    "or", "but", "if", "while", "because", "although",
    "this", "that", "these", "those", "it", "its", "i",
    "you", "he", "she", "we", "they", "them", "me",
    "my", "your", "his", "her", "our", "their", "who",
    "what", "which", "when", "where", "why", "how",
    "do", "does", "did", "have", "has", "had", "can",
    "could", "will", "would", "should", "may", "might",
    "must", "not", "no", "so", "than", "then", "also",
    "very", "more", "most", "some", "any", "all"
}


# --------------------------------------------------
# 2. Conjunctions
# --------------------------------------------------

CONJUNCTIONS = {
    "and", "but", "or", "nor", "for", "yet", "so",
    "although", "because", "since", "unless", "while",
    "whereas", "though", "however", "therefore"
}


# --------------------------------------------------
# 3. Extract features from one document
# --------------------------------------------------

def extract_features(text):

    if not isinstance(text, str):
        text = ""

    # Tokenize words
    words = re.findall(r"\b[\w']+\b", text.lower())

    # Split sentences
    sentences = [
        s.strip()
        for s in re.split(r"[.!?]+", text)
        if s.strip()
    ]

    word_count = len(words)
    unique_words = len(set(words))
    sentence_count = len(sentences)

    # Stopwords
    stopword_count = sum(
        word in STOPWORDS for word in words
    )

    # Conjunctions
    conjunction_count = sum(
        word in CONJUNCTIONS for word in words
    )

    # Word lengths
    word_lengths = [len(word) for word in words]

    # Sentence lengths
    sentence_word_lengths = [
        len(re.findall(r"\b[\w']+\b", sentence))
        for sentence in sentences
    ]

    # Punctuation
    punctuation_count = sum(
        not char.isalnum() and not char.isspace()
        for char in text
    )

    character_count = len(text)

    # Vocabulary diversity
    vocabulary_diversity = (
        unique_words / word_count
        if word_count else 0
    )

    # Extract 20 linguistic features
    features = {

        "word_count": word_count,

        "unique_word_count": unique_words,

        "sentence_count": sentence_count,

        "average_sentence_length": (
            np.mean(sentence_word_lengths)
            if sentence_word_lengths else 0
        ),

        "sentence_length_std": (
            np.std(sentence_word_lengths)
            if sentence_word_lengths else 0
        ),

        "average_word_length": (
            np.mean(word_lengths)
            if word_lengths else 0
        ),

        "word_length_std": (
            np.std(word_lengths)
            if word_lengths else 0
        ),

        "stopword_count": stopword_count,

        "stopword_ratio": (
            stopword_count / word_count
            if word_count else 0
        ),

        "conjunction_count": conjunction_count,

        "conjunction_ratio": (
            conjunction_count / word_count
            if word_count else 0
        ),

        "punctuation_count": punctuation_count,

        "punctuation_ratio": (
            punctuation_count / character_count
            if character_count else 0
        ),

        "character_count": character_count,

        "average_sentence_characters": (
            np.mean([len(s) for s in sentences])
            if sentences else 0
        ),

        "vocabulary_diversity": vocabulary_diversity,

        "uppercase_count": sum(
            char.isupper() for char in text
        ),

        "digit_count": sum(
            char.isdigit() for char in text
        ),

        "question_mark_count": text.count("?"),

        "exclamation_mark_count": text.count("!")

    }

    return features


# --------------------------------------------------
# 4. Extract features from complete DataFrame
# --------------------------------------------------

def extract_features_dataframe(df):

    feature_rows = [
        extract_features(text)
        for text in df["text"]
    ]

    features_df = pd.DataFrame(feature_rows)

    # Preserve binary labels
    features_df["label"] = df["label"].values

    return features_df


# --------------------------------------------------
# 5. Process individual dataset
# --------------------------------------------------

PROCESSED_DIR = OUTPUT_DIR / "processed"

FEATURE_DIR = OUTPUT_DIR / "linguistic_features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)


def process_dataset(split_name):

    print(f"\nProcessing {split_name} dataset...")

    input_file = (
        PROCESSED_DIR / f"{split_name}.parquet"
    )

    output_file = (
        FEATURE_DIR / f"{split_name}_features.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_file}"
        )

    # Load processed dataset
    df = pd.read_parquet(input_file)

    print("Documents loaded:", len(df))

    # Extract linguistic features
    features_df = extract_features_dataframe(df)

    # Save features
    features_df.to_parquet(
        output_file,
        index=False
    )

    print("Documents processed:", len(features_df))
    print("Linguistic features:", len(features_df.columns) - 1)

    print(
        "Human-written:",
        (features_df["label"] == 0).sum()
    )

    print(
        "AI-generated:",
        (features_df["label"] == 1).sum()
    )

    print("Saved:", output_file)


# --------------------------------------------------
# 6. Process all datasets
# --------------------------------------------------

def main():

    print("=" * 55)
    print("LINGUISTIC FEATURE EXTRACTION")
    print("=" * 55)

    datasets = [
        "train",
        "validation",
        "test"
    ]

    for split in datasets:
        process_dataset(split)

    print("\n" + "=" * 55)
    print("ALL LINGUISTIC FEATURES EXTRACTED SUCCESSFULLY!")
    print("=" * 55)


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

if __name__ == "__main__":
    main()
