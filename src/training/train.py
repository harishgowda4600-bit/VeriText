
import json
import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from scipy.sparse import load_npz
from pathlib import Path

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
# 1. Directory configuration
# --------------------------------------------------

TFIDF_DIR = OUTPUT_DIR / "tfidf_features"

REPORT_DIR = OUTPUT_DIR / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load TF-IDF matrices and labels
# --------------------------------------------------

def load_data():

    print("\nLoading TF-IDF datasets...")

    X_train = load_npz(TFIDF_DIR / "X_train.npz")
    X_val = load_npz(TFIDF_DIR / "X_validation.npz")
    X_test = load_npz(TFIDF_DIR / "X_test.npz")

    y_train = pd.read_parquet(
        TFIDF_DIR / "y_train.parquet"
    )["label"].to_numpy()

    y_val = pd.read_parquet(
        TFIDF_DIR / "y_validation.parquet"
    )["label"].to_numpy()

    y_test = pd.read_parquet(
        TFIDF_DIR / "y_test.parquet"
    )["label"].to_numpy()

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


# --------------------------------------------------
# 3. Evaluation function
# --------------------------------------------------

def evaluate_model(model, X, y, dataset_name):

    predictions = model.predict(X)

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision": float(
            precision_score(
                y, predictions,
                average="binary",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, predictions,
                average="binary",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y, predictions,
                average="binary",
                zero_division=0
            )
        )
    }

    print(f"\n{dataset_name} Results")
    print("-" * 40)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            predictions,
            target_names=["Human-written", "AI-generated"],
            zero_division=0
        )
    )

    return metrics, predictions


# --------------------------------------------------
# 4. Train Extra Trees
# --------------------------------------------------

def main():

    print("=" * 55)
    print("EXTRA TREES CLASSIFIER TRAINING")
    print("=" * 55)

    # Load datasets
    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_data()
    )

    # Initialize classifier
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
    print("Please wait. Training may take some time on CPU.")

    model.fit(X_train, y_train)

    print("\nTraining completed successfully!")

    # Save trained model
    model_path = MODEL_DIR / "extra_trees_tfidf.joblib"

    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    # Validation evaluation
    val_metrics, val_predictions = evaluate_model(
        model,
        X_val,
        y_val,
        "VALIDATION"
    )

    # Final test evaluation
    test_metrics, test_predictions = evaluate_model(
        model,
        X_test,
        y_test,
        "TEST"
    )

    # --------------------------------------------------
    # 5. Save evaluation metrics
    # --------------------------------------------------

    all_metrics = {
        "model": "Extra Trees + TF-IDF",
        "validation": val_metrics,
        "test": test_metrics
    }

    metrics_path = REPORT_DIR / "extra_trees_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_metrics, file, indent=4)

    print("\nMetrics saved:", metrics_path)

    # --------------------------------------------------
    # 6. Save classification report
    # --------------------------------------------------

    report = classification_report(
        y_test,
        test_predictions,
        target_names=["Human-written", "AI-generated"],
        output_dict=True,
        zero_division=0
    )

    report_path = REPORT_DIR / "extra_trees_classification_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------------------
    # 7. Generate confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Human-written", "AI-generated"]
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title("Extra Trees - TF-IDF Confusion Matrix")
    plt.tight_layout()

    confusion_path = REPORT_DIR / "extra_trees_confusion_matrix.png"

    plt.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nConfusion matrix saved:", confusion_path)

    # --------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("EXTRA TREES TRAINING COMPLETED")
    print("=" * 55)

    print(f"Test Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall   : {test_metrics['recall']:.4f}")
    print(f"Test F1 Score : {test_metrics['f1_score']:.4f}")


# --------------------------------------------------
# 9. Execute
# --------------------------------------------------

if __name__ == "__main__":
    main()
