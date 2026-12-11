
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
    f1_score
)

from config import MODEL_DIR, OUTPUT_DIR, TEST_FILE

print("=" * 65)
print("DOCUMENT LENGTH-WISE EVALUATION")
print("=" * 65)

# --------------------------------------------------
# 1. Load original test dataset
# --------------------------------------------------

print("\nLoading original test dataset...")

original_df = pd.read_parquet(TEST_FILE)

# Apply the same binary filtering and duplicate-removal
# logic used during preprocessing.
original_df = original_df[
    original_df["text_type"].isin(
        ["human_written", "ai_generated"]
    )
].copy()

original_df["label"] = original_df["text_type"].map({
    "human_written": 0,
    "ai_generated": 1
})

original_df = original_df.dropna(subset=["text"])
original_df["text"] = original_df["text"].astype(str)
original_df["text"] = original_df["text"].str.strip()

original_df = original_df[
    original_df["text"] != ""
].copy()

original_df = original_df.drop_duplicates(
    subset=["text"],
    keep="first"
).reset_index(drop=True)

# Calculate word count using the same approach
# as the linguistic feature extraction.
original_df["word_count"] = (
    original_df["text"].str.split().str.len()
)

print("Original filtered test documents:", len(original_df))

# --------------------------------------------------
# 2. Load saved test labels
# --------------------------------------------------

y_df = pd.read_parquet(
    OUTPUT_DIR / "tfidf_features" / "y_test.parquet"
)

y_test = y_df["label"].to_numpy()

if len(original_df) != len(y_test):
    raise ValueError(
        "Original test rows and saved test labels do not match. "
        "Check the preprocessing row order before continuing."
    )

if not (original_df["label"].to_numpy() == y_test).all():
    raise ValueError(
        "Original labels and saved test labels are not aligned."
    )

# --------------------------------------------------
# 3. Load test features
# --------------------------------------------------

print("\nLoading test features...")

X_tfidf = load_npz(
    OUTPUT_DIR / "tfidf_features" / "X_test.npz"
)

linguistic_df = pd.read_parquet(
    OUTPUT_DIR / "linguistic_features" / "test_features.parquet"
)

# Remove target column
if "label" in linguistic_df.columns:
    linguistic_df = linguistic_df.drop(columns=["label"])

if len(linguistic_df) != len(original_df):
    raise ValueError("Linguistic feature rows do not match test documents!")

if X_tfidf.shape[0] != len(original_df):
    raise ValueError("TF-IDF rows do not match test documents!")

# --------------------------------------------------
# 4. Combine features
# --------------------------------------------------

X_test = hstack(
    [X_tfidf, linguistic_df.to_numpy()],
    format="csr"
)

# --------------------------------------------------
# 5. Load Random Forest model
# --------------------------------------------------

print("\nLoading Random Forest model...")

model = joblib.load(
    MODEL_DIR / "random_forest_tfidf_linguistic.joblib"
)

if X_test.shape[1] != model.n_features_in_:
    raise ValueError("Model and test feature dimensions do not match!")

# --------------------------------------------------
# 6. Predict
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# --------------------------------------------------
# 7. Define document length groups
# --------------------------------------------------

original_df["length_category"] = pd.cut(
    original_df["word_count"],
    bins=[0, 100, 300, 600, float("inf")],
    labels=[
        "Short (1-100)",
        "Medium (101-300)",
        "Long (301-600)",
        "Very Long (600+)"
    ],
    include_lowest=True
)

# --------------------------------------------------
# 8. Evaluate each category
# --------------------------------------------------

results = []

print("\n" + "=" * 65)
print("LENGTH-WISE PERFORMANCE RESULTS")
print("=" * 65)

for category in original_df["length_category"].cat.categories:

    mask = (
        original_df["length_category"] == category
    ).to_numpy()

    if mask.sum() == 0:
        print(f"\n{category}: No documents available")
        continue

    actual = y_test[mask]
    predicted = y_pred[mask]

    result = {
        "document_length": str(category),
        "document_count": int(mask.sum()),
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(actual, predicted, zero_division=0)
        )
    }

    results.append(result)

    print(f"\n{category}")
    print("-" * 45)
    print("Documents:", result["document_count"])
    print(f"Accuracy:  {result['accuracy']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall:    {result['recall']:.4f}")
    print(f"F1-score:  {result['f1_score']:.4f}")

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

evaluation_dir = (
    OUTPUT_DIR / "evaluation" / "length_wise"
)

evaluation_dir.mkdir(
    parents=True,
    exist_ok=True
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    evaluation_dir / "length_wise_metrics.csv",
    index=False
)

with open(
    evaluation_dir / "length_wise_metrics.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

# --------------------------------------------------
# 10. Plot accuracy comparison
# --------------------------------------------------

if not results_df.empty:

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="document_length",
        y="accuracy"
    )

    plt.ylim(0, 1)
    plt.xlabel("Document Length")
    plt.ylabel("Accuracy")
    plt.title("Random Forest Accuracy by Document Length")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        evaluation_dir / "length_wise_accuracy.png",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 11. Plot F1-score comparison
# --------------------------------------------------

if not results_df.empty:

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="document_length",
        y="f1_score"
    )

    plt.ylim(0, 1)
    plt.xlabel("Document Length")
    plt.ylabel("F1-score")
    plt.title("Random Forest F1-score by Document Length")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        evaluation_dir / "length_wise_f1_score.png",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 12. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("LENGTH-WISE EVALUATION COMPLETED")
print("=" * 65)

print("\nSaved files:")
print(evaluation_dir)
print("1. length_wise_metrics.csv")
print("2. length_wise_metrics.json")
print("3. length_wise_accuracy.png")
print("4. length_wise_f1_score.png")
