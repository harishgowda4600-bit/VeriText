
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.sparse import load_npz, hstack, csr_matrix

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

from config import OUTPUT_DIR, MODEL_DIR


# --------------------------------------------------
# PATHS
# --------------------------------------------------

TFIDF_DIR = OUTPUT_DIR / "tfidf_features"
LINGUISTIC_DIR = OUTPUT_DIR / "linguistic_features"

EVALUATION_DIR = OUTPUT_DIR / "evaluation"
COMPARISON_DIR = EVALUATION_DIR / "model_comparison"

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

def load_validation_data():

    print("\nLoading validation dataset...")

    X_tfidf = load_npz(
        TFIDF_DIR / "X_validation.npz"
    )

    y = pd.read_parquet(
        TFIDF_DIR / "y_validation.parquet"
    )["label"].to_numpy()

    linguistic_df = pd.read_parquet(
        LINGUISTIC_DIR / "validation_features.parquet"
    )

    if not np.array_equal(
        y,
        linguistic_df["label"].to_numpy()
    ):
        raise ValueError("Validation label mismatch!")

    numeric_features = linguistic_df.drop(
        columns=["label"]
    ).to_numpy(dtype=np.float32)

    if X_tfidf.shape[0] != numeric_features.shape[0]:
        raise ValueError("Validation row count mismatch!")

    if not np.isfinite(numeric_features).all():
        raise ValueError("Non-finite linguistic features found!")

    X_linguistic = csr_matrix(numeric_features)

    X_combined = hstack(
        [X_tfidf, X_linguistic],
        format="csr",
        dtype=np.float32
    )

    print("TF-IDF shape:", X_tfidf.shape)
    print("Combined shape:", X_combined.shape)
    print("Validation documents:", len(y))

    return X_tfidf, X_combined, y


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

def get_models():

    return {
        "Extra Trees - TFIDF": {
            "path": MODEL_DIR / "extra_trees_tfidf.joblib",
            "features": "tfidf"
        },

        "Extra Trees - Fusion": {
            "path": MODEL_DIR / "extra_trees_tfidf_linguistic.joblib",
            "features": "combined"
        },

        "Random Forest - Fusion": {
            "path": MODEL_DIR / "random_forest_tfidf_linguistic.joblib",
            "features": "combined"
        },

        "Bagging - Fusion": {
            "path": MODEL_DIR / "bagging_tfidf_linguistic.joblib",
            "features": "combined"
        },

        "AdaBoost - Fusion": {
            "path": MODEL_DIR / "adaboost_tfidf_linguistic.joblib",
            "features": "combined"
        }
    }


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(name, model, X, y):

    print(f"\nEvaluating: {name}")

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    metrics = {
        "model": name,

        "accuracy": accuracy_score(
            y, predictions
        ),

        "precision": precision_score(
            y, predictions, zero_division=0
        ),

        "recall": recall_score(
            y, predictions, zero_division=0
        ),

        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "pr_auc": average_precision_score(
            y, probabilities
        )
    }

    # Save classification report
    report = classification_report(
        y,
        predictions,
        target_names=[
            "Human Written",
            "AI Generated"
        ],
        output_dict=True,
        zero_division=0
    )

    report_path = (
        COMPARISON_DIR /
        f"{name.lower().replace(' ', '_').replace('-', '')}_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # Save confusion matrix
    cm = confusion_matrix(y, predictions)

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

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    image_name = (
        name.lower().replace(" ", "_").replace("-", "")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        COMPARISON_DIR / image_name,
        dpi=300
    )

    plt.close()

    for key, value in metrics.items():
        if key != "model":
            metrics[key] = float(value)

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )
    print(
        f"Precision: {metrics['precision']:.4f}"
    )
    print(
        f"Recall: {metrics['recall']:.4f}"
    )
    print(
        f"F1-score: {metrics['f1_score']:.4f}"
    )
    print(
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )
    print(
        f"PR-AUC: {metrics['pr_auc']:.4f}"
    )

    return metrics, probabilities


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("=" * 65)

    X_tfidf, X_combined, y = load_validation_data()

    models = get_models()

    all_results = []
    roc_data = {}

    for name, details in models.items():

        model_path = details["path"]

        if not model_path.exists():
            print("\nSkipping missing model:", model_path)
            continue

        print("\n" + "-" * 65)

        model = joblib.load(model_path)

        if details["features"] == "tfidf":
            X = X_tfidf
        else:
            X = X_combined

        metrics, probabilities = evaluate_model(
            name,
            model,
            X,
            y
        )

        all_results.append(metrics)

        roc_data[name] = probabilities

    if not all_results:
        raise RuntimeError("No trained models were found!")

    # --------------------------------------------------
    # SAVE COMPARISON TABLE
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False
    )

    csv_path = COMPARISON_DIR / "model_comparison.csv"

    results_df.to_csv(
        csv_path,
        index=False
    )

    json_path = COMPARISON_DIR / "model_comparison.json"

    with open(json_path, "w") as file:
        json.dump(
            results_df.to_dict(orient="records"),
            file,
            indent=4
        )

    # --------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------

    plt.figure(figsize=(10, 7))

    for name, probabilities in roc_data.items():

        fpr, tpr, _ = roc_curve(
            y,
            probabilities
        )

        auc_value = roc_auc_score(
            y,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {auc_value:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve - Model Comparison")

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_path = COMPARISON_DIR / "model_comparison_roc.png"

    plt.savefig(
        roc_path,
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nBest validation model by F1-score:")

    print(
        results_df.iloc[0]["model"]
    )

    print("\nSaved outputs:")
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("ROC curve:", roc_path)
    print("Confusion matrices:", COMPARISON_DIR)

    print("\nMODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
