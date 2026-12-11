
import json
import joblib
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.sparse import load_npz, hstack, csr_matrix
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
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

    # Load TF-IDF matrix
    X_tfidf = load_npz(
        TFIDF_DIR / f"X_{split}.npz"
    )

    # Load labels
    y = pd.read_parquet(
        TFIDF_DIR / f"y_{split}.parquet"
    )["label"].to_numpy()

    # Load linguistic features
    linguistic_df = pd.read_parquet(
        LINGUISTIC_DIR / f"{split}_features.parquet"
    )

    # Separate labels from linguistic features
    linguistic_labels = linguistic_df["label"].to_numpy()

    # Verify labels
    if not np.array_equal(y, linguistic_labels):
        raise ValueError(
            f"Label mismatch in {split} dataset!"
        )

    # Remove label column
    numeric_features = linguistic_df.drop(
        columns=["label"]
    ).to_numpy(dtype=np.float32)

    # Verify row counts
    # FIX: Sparse matrices use shape[0], not len()
    if X_tfidf.shape[0] != numeric_features.shape[0]:
        raise ValueError(
            f"Row count mismatch in {split} dataset!"
        )

    # Verify feature values
    if not np.isfinite(numeric_features).all():
        raise ValueError(
            f"Non-finite linguistic values found in {split}!"
        )

    # Convert linguistic features into sparse matrix
    X_linguistic = csr_matrix(numeric_features)

    # Combine TF-IDF and linguistic features
    X_combined = hstack(
        [X_tfidf, X_linguistic],
        format="csr",
        dtype=np.float32
    )

    print(f"\n{split.upper()} DATA")
    print("TF-IDF shape:", X_tfidf.shape)
    print("Linguistic shape:", X_linguistic.shape)
    print("Combined shape:", X_combined.shape)

    return X_combined, y


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, X, y, split):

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

    print(f"\n{split.upper()} RESULTS")
    print("-" * 40)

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
# MAIN TRAINING
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TF-IDF + LINGUISTIC FEATURE FUSION")
    print("=" * 60)

    # Load datasets
    X_train, y_train = load_data("train")
    X_val, y_val = load_data("validation")
    X_test, y_test = load_data("test")

    # Create Extra Trees classifier
    model = ExtraTreesClassifier(
        n_estimators=100,
        max_features="sqrt",
        max_depth=40,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # Train model
    print("\nStarting Extra Trees training...")
    print("Please wait. Training may take some time.")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print(
        f"\nTraining completed in "
        f"{training_time:.2f} seconds"
    )

    # Save trained model
    model_path = (
        MODEL_DIR /
        "extra_trees_tfidf_linguistic.joblib"
    )

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)

    # Validation evaluation
    val_metrics, _ = evaluate_model(
        model,
        X_val,
        y_val,
        "validation"
    )

    # Test evaluation
    test_metrics, test_predictions = evaluate_model(
        model,
        X_test,
        y_test,
        "test"
    )

    # --------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------

    results = {
        "model": "TF-IDF + Linguistic Features + Extra Trees",
        "training_time_seconds": round(
            training_time, 2
        ),
        "validation": val_metrics,
        "test": test_metrics
    }

    metrics_path = (
        EVALUATION_DIR /
        "tfidf_linguistic_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4)

    # --------------------------------------------------
    # SAVE CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        y_test,
        test_predictions,
        target_names=[
            "Human Written",
            "AI Generated"
        ],
        output_dict=True,
        zero_division=0
    )

    report_path = (
        EVALUATION_DIR /
        "tfidf_linguistic_classification_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Human Written",
            "AI Generated"
        ]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        "TF-IDF + Linguistic Features - Confusion Matrix"
    )

    plt.tight_layout()

    cm_path = (
        EVALUATION_DIR /
        "tfidf_linguistic_confusion_matrix.png"
    )

    plt.savefig(
        cm_path,
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FUSION BASELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nSaved files:")
    print("Model:", model_path)
    print("Metrics:", metrics_path)
    print("Classification report:", report_path)
    print("Confusion matrix:", cm_path)


if __name__ == "__main__":
    main()
