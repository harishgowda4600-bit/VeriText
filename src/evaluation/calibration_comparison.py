
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import load_npz, hstack, csr_matrix

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation" / "calibration_comparison"

TFIDF_DIR = BASE_DIR / "outputs" / "tfidf_features"
LINGUISTIC_DIR = BASE_DIR / "outputs" / "linguistic_features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_tfidf_linguistic.joblib"

print("=" * 65)
print("PROBABILITY CALIBRATION COMPARISON")
print("=" * 65)


# ============================================================
# LOAD FEATURES
# ============================================================

print("\nLoading validation and test features...")

X_val_tfidf = load_npz(TFIDF_DIR / "X_validation.npz")
X_test_tfidf = load_npz(TFIDF_DIR / "X_test.npz")

val_df = pd.read_parquet(
    LINGUISTIC_DIR / "validation_features.parquet"
)

test_df = pd.read_parquet(
    LINGUISTIC_DIR / "test_features.parquet"
)

y_val = pd.read_parquet(
    TFIDF_DIR / "y_validation.parquet"
)["label"].to_numpy()

y_test = pd.read_parquet(
    TFIDF_DIR / "y_test.parquet"
)["label"].to_numpy()


# Remove target column from linguistic features
val_features = val_df.drop(columns=["label"], errors="ignore")
test_features = test_df.drop(columns=["label"], errors="ignore")

val_features = val_features.to_numpy(dtype=np.float32)
test_features = test_features.to_numpy(dtype=np.float32)

# Replace any unexpected non-finite feature values
val_features = np.nan_to_num(val_features)
test_features = np.nan_to_num(test_features)

# Combine TF-IDF and linguistic features
X_val = hstack(
    [X_val_tfidf, csr_matrix(val_features)],
    format="csr"
)

X_test = hstack(
    [X_test_tfidf, csr_matrix(test_features)],
    format="csr"
)

print("Validation feature shape:", X_val.shape)
print("Test feature shape:", X_test.shape)

if X_val.shape[0] != len(y_val):
    raise ValueError("Validation feature and label counts do not match.")

if X_test.shape[0] != len(y_test):
    raise ValueError("Test feature and label counts do not match.")

if X_val.shape[1] != X_test.shape[1]:
    raise ValueError("Validation and test feature dimensions do not match.")


# ============================================================
# LOAD TRAINED RANDOM FOREST
# ============================================================

print("\nLoading trained Random Forest model...")

model = joblib.load(MODEL_PATH)

if model.n_features_in_ != X_val.shape[1]:
    raise ValueError(
        f"Model expects {model.n_features_in_} features, "
        f"but received {X_val.shape[1]}."
    )

print("Random Forest loaded successfully!")


# ============================================================
# GET ORIGINAL PROBABILITIES
# ============================================================

print("\nGenerating validation probabilities...")

positive_class_index = np.where(model.classes_ == 1)[0][0]

p_val = model.predict_proba(X_val)[:, positive_class_index]

print("Generating test probabilities...")

p_test = model.predict_proba(X_test)[:, positive_class_index]


# ============================================================
# ISOTONIC CALIBRATION
# Fit only on validation predictions
# ============================================================

print("\nFitting Isotonic Calibration...")

isotonic = IsotonicRegression(
    y_min=0,
    y_max=1,
    out_of_bounds="clip"
)

isotonic.fit(p_val, y_val)

p_test_isotonic = isotonic.predict(p_test)

joblib.dump(
    isotonic,
    MODEL_DIR / "isotonic_calibrator.joblib"
)

print("Isotonic calibration completed!")


# ============================================================
# SIGMOID / PLATT CALIBRATION
# Fit only on validation predictions
# ============================================================

print("\nFitting Sigmoid Calibration...")

epsilon = 1e-6

def convert_to_logit(probabilities):
    probabilities = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


z_val = convert_to_logit(p_val)
z_test = convert_to_logit(p_test)

sigmoid = LogisticRegression(
    C=1e6,
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)

sigmoid.fit(z_val, y_val)

p_test_sigmoid = sigmoid.predict_proba(z_test)[:, 1]

joblib.dump(
    sigmoid,
    MODEL_DIR / "sigmoid_calibrator.joblib"
)

print("Sigmoid calibration completed!")


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_probabilities(y_true, probabilities, model_name):

    probabilities = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    predictions = (probabilities >= 0.50).astype(int)

    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_true, probabilities
        ),
        "Log Loss": log_loss(y_true, probabilities)
    }


# ============================================================
# COMPARE ALL THREE METHODS ON TEST SET
# ============================================================

print("\nEvaluating all methods on test data...")

results = []

results.append(
    evaluate_probabilities(
        y_test,
        p_test,
        "Original Random Forest"
    )
)

results.append(
    evaluate_probabilities(
        y_test,
        p_test_isotonic,
        "Random Forest + Isotonic"
    )
)

results.append(
    evaluate_probabilities(
        y_test,
        p_test_sigmoid,
        "Random Forest + Sigmoid"
    )
)

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("TEST SET CALIBRATION COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_DIR / "calibration_comparison.csv",
    index=False
)

with open(
    OUTPUT_DIR / "calibration_comparison.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# ============================================================
# CALIBRATION CURVE
# ============================================================

print("\nGenerating calibration comparison plot...")

probability_sets = {
    "Original Random Forest": p_test,
    "Isotonic Calibration": p_test_isotonic,
    "Sigmoid Calibration": p_test_sigmoid
}

plt.figure(figsize=(9, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

for name, probabilities in probability_sets.items():

    fraction_positive, mean_predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=name
    )

plt.xlabel("Mean Predicted AI Probability")
plt.ylabel("Actual Fraction of AI Documents")

plt.title("Test Set Probability Calibration Comparison")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "calibration_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 65)
print("CALIBRATION COMPARISON COMPLETED")
print("=" * 65)

print("\nSaved results:")
print(OUTPUT_DIR)

print("\nSaved calibrators:")
print(MODEL_DIR / "isotonic_calibrator.joblib")
print(MODEL_DIR / "sigmoid_calibrator.joblib")

print("\nAll evaluation files generated successfully!")
