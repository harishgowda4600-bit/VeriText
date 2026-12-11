
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import hstack, load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from config import OUTPUT_DIR, MODEL_DIR

print("=" * 70)
print("CLASSIFICATION THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Load validation features
# --------------------------------------------------

X_tfidf = load_npz(
    OUTPUT_DIR / "tfidf_features" / "X_validation.npz"
)

linguistic_df = pd.read_parquet(
    OUTPUT_DIR / "linguistic_features" /
    "validation_features.parquet"
)

y_df = pd.read_parquet(
    OUTPUT_DIR / "tfidf_features" / "y_validation.parquet"
)

if "label" not in y_df.columns:
    raise ValueError("Label column not found!")

y_true = y_df["label"].astype(int).to_numpy()

if "label" in linguistic_df.columns:
    linguistic_df = linguistic_df.drop(columns=["label"])

X_linguistic = linguistic_df.to_numpy(dtype=np.float32)

if X_tfidf.shape[0] != len(y_true):
    raise ValueError("TF-IDF and label count mismatch!")

if X_linguistic.shape[0] != len(y_true):
    raise ValueError("Linguistic and label count mismatch!")

X_combined = hstack(
    [X_tfidf, X_linguistic],
    format="csr"
)

print("Validation documents:", len(y_true))
print("Combined feature shape:", X_combined.shape)

# --------------------------------------------------
# 2. Load trained Random Forest model
# --------------------------------------------------

model_path = (
    MODEL_DIR / "random_forest_tfidf_linguistic.joblib"
)

model = joblib.load(model_path)

print("\nRandom Forest model loaded.")

# --------------------------------------------------
# 3. Generate AI probabilities
# --------------------------------------------------

probabilities = model.predict_proba(X_combined)[:, 1]

# --------------------------------------------------
# 4. Evaluate different thresholds
# --------------------------------------------------

thresholds = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]

results = []

for threshold in thresholds:

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(
            precision_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "Recall": round(
            recall_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "F1_Score": round(
            f1_score(y_true, y_pred, zero_division=0) * 100, 2
        ),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Negatives": int(tn),
        "True_Positives": int(tp)
    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\n" + "=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

output_dir = OUTPUT_DIR / "evaluation" / "threshold_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output_dir / "threshold_comparison.csv",
    index=False
)

print("\nResults saved in:", output_dir)
print("\nThreshold analysis completed successfully!")
