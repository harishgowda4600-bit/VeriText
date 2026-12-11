
import json
import time
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz, hstack, csr_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from config import OUTPUT_DIR, MODEL_DIR


# --------------------------------------------------
# PATHS
# --------------------------------------------------

TFIDF_DIR = OUTPUT_DIR / "tfidf_features"
LINGUISTIC_DIR = OUTPUT_DIR / "linguistic_features"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data(split):

    print(f"\nLoading {split} dataset...")

    X_tfidf = load_npz(
        TFIDF_DIR / f"X_{split}.npz"
    )

    y = pd.read_parquet(
        TFIDF_DIR / f"y_{split}.parquet"
    )["label"].to_numpy()

    linguistic_df = pd.read_parquet(
        LINGUISTIC_DIR / f"{split}_features.parquet"
    )

    linguistic_labels = linguistic_df["label"].to_numpy()

    if not np.array_equal(y, linguistic_labels):
        raise ValueError(
            f"Label mismatch in {split} dataset!"
        )

    numeric_features = linguistic_df.drop(
        columns=["label"]
    ).to_numpy(dtype=np.float32)

    if X_tfidf.shape[0] != numeric_features.shape[0]:
        raise ValueError(
            f"Row count mismatch in {split} dataset!"
        )

    if not np.isfinite(numeric_features).all():
        raise ValueError(
            f"Non-finite values found in {split}!"
        )

    X_linguistic = csr_matrix(numeric_features)

    X_combined = hstack(
        [X_tfidf, X_linguistic],
        format="csr",
        dtype=np.float32
    )

    print("TF-IDF shape:", X_tfidf.shape)
    print("Linguistic shape:", X_linguistic.shape)
    print("Combined shape:", X_combined.shape)

    return X_combined, y


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        )
    }

    print("\nVALIDATION RESULTS")
    print("-" * 45)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            target_names=[
                "Human Written",
                "AI Generated"
            ],
            zero_division=0
        )
    )

    return metrics, predictions


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("RANDOM FOREST CLASSIFIER")
    print("TF-IDF + LINGUISTIC FEATURE FUSION")
    print("=" * 60)

    # Load training and validation data
    X_train, y_train = load_data("train")
    X_val, y_val = load_data("validation")

    # Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=100,
        max_features="sqrt",
        max_depth=40,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # Train
    print("\nStarting Random Forest training...")
    print("Training may take some time on your CPU.")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print(
        f"\nTraining completed in "
        f"{training_time:.2f} seconds"
    )

    # Save model
    model_path = (
        MODEL_DIR /
        "random_forest_tfidf_linguistic.joblib"
    )

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)

    # Validation evaluation only
    # Keep the test set reserved for final reporting
    val_metrics, predictions = evaluate_model(
        model,
        X_val,
        y_val
    )

    # Save metrics
    results = {
        "model": "Random Forest + TF-IDF + Linguistic Features",
        "training_time_seconds": round(training_time, 2),
        "validation": val_metrics
    }

    metrics_path = (
        EVALUATION_DIR /
        "random_forest_validation_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4)

    # Save classification report
    report = classification_report(
        y_val,
        predictions,
        target_names=[
            "Human Written",
            "AI Generated"
        ],
        output_dict=True,
        zero_division=0
    )

    report_path = (
        EVALUATION_DIR /
        "random_forest_validation_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("RANDOM FOREST TRAINING COMPLETED")
    print("=" * 60)

    print("Model:", model_path)
    print("Metrics:", metrics_path)
    print("Classification report:", report_path)


if __name__ == "__main__":
    main()
