
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from scipy.sparse import hstack, load_npz
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from config import OUTPUT_DIR, MODEL_DIR

print("=" * 70)
print("PROBABILITY CALIBRATION ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Load validation features and labels
# --------------------------------------------------

X_tfidf = load_npz(
    OUTPUT_DIR / "tfidf_features" / "X_validation.npz"
)

linguistic_df = pd.read_parquet(
    OUTPUT_DIR / "linguistic_features" /
    "validation_features.parquet"
)

y_df = pd.read_parquet(
    OUTPUT_DIR / "tfidf_features" /
    "y_validation.parquet"
)

if "label" not in y_df.columns:
    raise ValueError("Validation label column missing!")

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

# --------------------------------------------------
# 2. Load trained Random Forest model
# --------------------------------------------------

model = joblib.load(
    MODEL_DIR / "random_forest_tfidf_linguistic.joblib"
)

print("Random Forest model loaded successfully.")

# --------------------------------------------------
# 3. Generate probabilities
# --------------------------------------------------

probabilities = model.predict_proba(X_combined)[:, 1]

# --------------------------------------------------
# 4. Calculate Brier score
# --------------------------------------------------

brier = brier_score_loss(y_true, probabilities)

print("\nBRIER SCORE:", round(brier, 5))

# Lower Brier score is better.
# A score of 0 represents perfect probability predictions.

# --------------------------------------------------
# 5. Calculate calibration curve
# --------------------------------------------------

fraction_positive, mean_predicted = calibration_curve(
    y_true,
    probabilities,
    n_bins=10,
    strategy="uniform"
)

calibration_df = pd.DataFrame({
    "Mean_Predicted_Probability": mean_predicted,
    "Actual_AI_Fraction": fraction_positive
})

print("\nCALIBRATION TABLE")
print(calibration_df.round(4).to_string(index=False))

# --------------------------------------------------
# 6. Calculate probability distribution
# --------------------------------------------------

probability_bins = [0, 0.1, 0.2, 0.3, 0.4,
                    0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

probability_labels = [
    "0.0-0.1", "0.1-0.2", "0.2-0.3",
    "0.3-0.4", "0.4-0.5", "0.5-0.6",
    "0.6-0.7", "0.7-0.8", "0.8-0.9",
    "0.9-1.0"
]

probability_groups = pd.cut(
    probabilities,
    bins=probability_bins,
    labels=probability_labels,
    include_lowest=True
)

distribution_df = pd.DataFrame({
    "Probability_Range": probability_groups,
    "Actual_Label": y_true
})

distribution = distribution_df.groupby(
    "Probability_Range",
    observed=False
).agg(
    Documents=("Actual_Label", "count"),
    Actual_AI_Documents=("Actual_Label", "sum")
).reset_index()

distribution["Actual_AI_Percentage"] = np.where(
    distribution["Documents"] > 0,
    distribution["Actual_AI_Documents"] /
    distribution["Documents"] * 100,
    0
)

print("\nPROBABILITY DISTRIBUTION")
print(distribution.round(2).to_string(index=False))

# --------------------------------------------------
# 7. Save calibration plot
# --------------------------------------------------

output_dir = OUTPUT_DIR / "evaluation" / "calibration"
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Random Forest"
)

plt.xlabel("Mean Predicted AI Probability")
plt.ylabel("Actual Fraction of AI Documents")
plt.title("Random Forest Probability Calibration")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "calibration_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. Save numerical results
# --------------------------------------------------

calibration_df.to_csv(
    output_dir / "calibration_table.csv",
    index=False
)

distribution.to_csv(
    output_dir / "probability_distribution.csv",
    index=False
)

summary = {
    "brier_score": round(float(brier), 5),
    "validation_documents": int(len(y_true)),
    "calibration_bins": int(len(calibration_df))
}

import json

with open(output_dir / "calibration_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("CALIBRATION ANALYSIS COMPLETED")
print("=" * 70)

print("Brier Score:", round(brier, 5))
print("Results saved in:", output_dir)
