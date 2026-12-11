
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

from config import MODEL_DIR, OUTPUT_DIR

print("=" * 65)
print("FINAL RANDOM FOREST TEST EVALUATION")
print("=" * 65)

# 1. Load TF-IDF features
print("\nLoading test TF-IDF features...")

X_tfidf = load_npz(
    OUTPUT_DIR / "tfidf_features" / "X_test.npz"
)

# 2. Load linguistic features
print("Loading linguistic features...")

linguistic_df = pd.read_parquet(
    OUTPUT_DIR / "linguistic_features" / "test_features.parquet"
)

# IMPORTANT: Remove label from feature columns
if "label" in linguistic_df.columns:
    linguistic_df = linguistic_df.drop(columns=["label"])

# 3. Load labels separately
y_df = pd.read_parquet(
    OUTPUT_DIR / "tfidf_features" / "y_test.parquet"
)

y_test = y_df["label"].to_numpy()

print("\nLinguistic feature count:", linguistic_df.shape[1])
print("TF-IDF feature count:", X_tfidf.shape[1])

# 4. Load trained model
model_path = MODEL_DIR / "random_forest_tfidf_linguistic.joblib"

print("\nLoading Random Forest model...")

model = joblib.load(model_path)

expected_features = model.n_features_in_

print("Model expected features:", expected_features)

# 5. Validate dimensions
if X_tfidf.shape[0] != len(linguistic_df):
    raise ValueError("TF-IDF and linguistic row counts do not match!")

if X_tfidf.shape[0] != len(y_test):
    raise ValueError("Feature and label row counts do not match!")

if X_tfidf.shape[1] + linguistic_df.shape[1] != expected_features:
    raise ValueError("Feature count does not match trained model!")

# 6. Combine features
print("\nCombining features...")

X_test = hstack(
    [X_tfidf, linguistic_df.to_numpy()],
    format="csr"
)

print("Combined test shape:", X_test.shape)

# 7. Generate predictions
print("\nGenerating predictions...")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 8. Calculate metrics
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "pr_auc": float(average_precision_score(y_test, y_prob))
}

print("\n" + "=" * 65)
print("FINAL RANDOM FOREST TEST RESULTS")
print("=" * 65)

for name, value in metrics.items():
    print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

# 9. Classification report
print("\nClassification Report:\n")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Human Written", "AI Generated"],
    output_dict=True
)

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Human Written", "AI Generated"]
    )
)

# 10. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# 11. Save results
evaluation_dir = OUTPUT_DIR / "evaluation" / "final_test"
evaluation_dir.mkdir(parents=True, exist_ok=True)

with open(evaluation_dir / "final_test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open(evaluation_dir / "final_test_report.json", "w") as f:
    json.dump(report, f, indent=4)

# 12. Save confusion matrix image
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Human Written", "AI Generated"],
    yticklabels=["Human Written", "AI Generated"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Random Forest - Final Test Confusion Matrix")

plt.tight_layout()

plt.savefig(
    evaluation_dir / "final_test_confusion_matrix.png",
    dpi=300
)

plt.close()

# 13. Save predictions
predictions_df = pd.DataFrame({
    "actual_label": y_test,
    "predicted_label": y_pred,
    "ai_probability": y_prob
})

predictions_df.to_csv(
    evaluation_dir / "test_predictions.csv",
    index=False
)

print("\nSaved outputs:")
print("Metrics:", evaluation_dir / "final_test_metrics.json")
print("Report:", evaluation_dir / "final_test_report.json")
print("Confusion Matrix:", evaluation_dir / "final_test_confusion_matrix.png")
print("Predictions:", evaluation_dir / "test_predictions.csv")

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 65)
