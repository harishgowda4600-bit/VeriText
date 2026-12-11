
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

from config import OUTPUT_DIR


# --------------------------------------------------
# 1. Directory configuration
# --------------------------------------------------

PROCESSED_DIR = OUTPUT_DIR / "processed"

TFIDF_DIR = OUTPUT_DIR / "tfidf_features"

TFIDF_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TF-IDF configuration
# --------------------------------------------------

MAX_FEATURES = 10000

NGRAM_RANGE = (1, 2)

MIN_DF = 2

MAX_DF = 0.95


# --------------------------------------------------
# 3. Load dataset
# --------------------------------------------------

def load_dataset(split_name):

    file_path = PROCESSED_DIR / f"{split_name}.parquet"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_parquet(file_path)

    return df


# --------------------------------------------------
# 4. Main TF-IDF extraction
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 55)

    # Load datasets
    train_df = load_dataset("train")
    val_df = load_dataset("validation")
    test_df = load_dataset("test")

    print("\nDataset sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))

    # Initialize vectorizer
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_df=MAX_DF,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32
    )

    # Fit only on training data
    print("\nFitting TF-IDF on training data...")

    X_train = vectorizer.fit_transform(
        train_df["text"]
    )

    # Transform validation data
    print("Transforming validation data...")

    X_val = vectorizer.transform(
        val_df["text"]
    )

    # Transform test data
    print("Transforming test data...")

    X_test = vectorizer.transform(
        test_df["text"]
    )

    # Extract labels
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    # Save sparse feature matrices
    save_npz(
        TFIDF_DIR / "X_train.npz",
        X_train
    )

    save_npz(
        TFIDF_DIR / "X_validation.npz",
        X_val
    )

    save_npz(
        TFIDF_DIR / "X_test.npz",
        X_test
    )

    # Save labels
    pd.DataFrame({"label": y_train}).to_parquet(
        TFIDF_DIR / "y_train.parquet",
        index=False
    )

    pd.DataFrame({"label": y_val}).to_parquet(
        TFIDF_DIR / "y_validation.parquet",
        index=False
    )

    pd.DataFrame({"label": y_test}).to_parquet(
        TFIDF_DIR / "y_test.parquet",
        index=False
    )

    # Save fitted vectorizer
    joblib.dump(
        vectorizer,
        TFIDF_DIR / "tfidf_vectorizer.joblib"
    )

    # Display results
    print("\n" + "=" * 55)
    print("TF-IDF EXTRACTION RESULTS")
    print("=" * 55)

    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_val.shape)
    print("Testing matrix:", X_test.shape)

    print("\nVocabulary size:", len(vectorizer.vocabulary_))

    print("Training non-zero values:", X_train.nnz)
    print("Validation non-zero values:", X_val.nnz)
    print("Testing non-zero values:", X_test.nnz)

    print("\nData type:", X_train.dtype)

    print("\nAll TF-IDF files saved successfully!")


# --------------------------------------------------
# 5. Execute
# --------------------------------------------------

if __name__ == "__main__":
    main()
