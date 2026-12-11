
import pandas as pd
import numpy as np
import json

from config import TEST_FILE, OUTPUT_DIR

print("=" * 70)
print("MISCLASSIFICATION ERROR ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Load original test dataset
# --------------------------------------------------

df = pd.read_parquet(TEST_FILE)

df = df[
    df["text_type"].isin(["human_written", "ai_generated"])
].copy()

df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

df["label"] = df["text_type"].map({
    "human_written": 0,
    "ai_generated": 1
})

# --------------------------------------------------
# 2. Load processed test data and predictions
# --------------------------------------------------

processed = pd.read_parquet(
    OUTPUT_DIR / "processed" / "test.parquet"
)

predictions = pd.read_csv(
    OUTPUT_DIR / "evaluation" / "final_test" /
    "test_predictions.csv"
)

if not df["text"].equals(processed["text"]):
    raise ValueError("Test text order mismatch!")

if not df["label"].equals(processed["label"]):
    raise ValueError("Test labels mismatch!")

if len(df) != len(predictions):
    raise ValueError("Prediction count mismatch!")

if not np.array_equal(
    df["label"].to_numpy(),
    predictions["actual_label"].to_numpy()
):
    raise ValueError("Prediction labels are not aligned!")

df["predicted_label"] = predictions["predicted_label"].astype(int)
df["ai_probability"] = predictions["ai_probability"].astype(float)

# --------------------------------------------------
# 3. Calculate document properties
# --------------------------------------------------

df["word_count"] = df["text"].str.split().str.len()
df["character_count"] = df["text"].str.len()

df["error_type"] = "Correct"

df.loc[
    (df["label"] == 1) & (df["predicted_label"] == 0),
    "error_type"
] = "False Negative"

df.loc[
    (df["label"] == 0) & (df["predicted_label"] == 1),
    "error_type"
] = "False Positive"

errors = df[df["error_type"] != "Correct"].copy()

print("\nTOTAL TEST DOCUMENTS:", len(df))
print("TOTAL MISCLASSIFICATIONS:", len(errors))

print("\nERROR DISTRIBUTION:")
print(errors["error_type"].value_counts().to_string())

# --------------------------------------------------
# 4. Analyze false negatives
# --------------------------------------------------

fn = errors[errors["error_type"] == "False Negative"]

print("\n" + "=" * 70)
print("FALSE NEGATIVE ANALYSIS - AI CLASSIFIED AS HUMAN")
print("=" * 70)

print("\nAI MODEL-WISE FALSE NEGATIVES:")
print(fn["model"].value_counts().to_string())

print("\nFALSE NEGATIVE WORD COUNT:")
print(fn["word_count"].describe().round(2).to_string())

print("\nFALSE NEGATIVE AI PROBABILITY:")
print(fn["ai_probability"].describe().round(4).to_string())

# --------------------------------------------------
# 5. Analyze false positives
# --------------------------------------------------

fp = errors[errors["error_type"] == "False Positive"]

print("\n" + "=" * 70)
print("FALSE POSITIVE ANALYSIS - HUMAN CLASSIFIED AS AI")
print("=" * 70)

print("\nHUMAN SOURCE-WISE FALSE POSITIVES:")
print(fp["source"].value_counts().to_string())

print("\nFALSE POSITIVE WORD COUNT:")
print(fp["word_count"].describe().round(2).to_string())

print("\nFALSE POSITIVE AI PROBABILITY:")
print(fp["ai_probability"].describe().round(4).to_string())

# --------------------------------------------------
# 6. Compare errors with correctly classified data
# --------------------------------------------------

correct = df[df["error_type"] == "Correct"]

print("\n" + "=" * 70)
print("ERRORS VS CORRECT PREDICTIONS")
print("=" * 70)

comparison = pd.DataFrame({
    "Group": ["Correct", "False Negative", "False Positive"],
    "Documents": [
        len(correct),
        len(fn),
        len(fp)
    ],
    "Average_Word_Count": [
        correct["word_count"].mean(),
        fn["word_count"].mean(),
        fp["word_count"].mean()
    ],
    "Median_Word_Count": [
        correct["word_count"].median(),
        fn["word_count"].median(),
        fp["word_count"].median()
    ],
    "Average_AI_Probability": [
        correct["ai_probability"].mean(),
        fn["ai_probability"].mean(),
        fp["ai_probability"].mean()
    ]
})

print(comparison.round(3).to_string(index=False))

# --------------------------------------------------
# 7. Save detailed error documents
# --------------------------------------------------

output_dir = OUTPUT_DIR / "evaluation" / "error_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

# Save metadata and text for all errors
errors.to_csv(
    output_dir / "misclassified_documents.csv",
    index=False
)

# Save separate error categories
fn.to_csv(
    output_dir / "false_negatives.csv",
    index=False
)

fp.to_csv(
    output_dir / "false_positives.csv",
    index=False
)

comparison.to_csv(
    output_dir / "error_vs_correct_comparison.csv",
    index=False
)

# --------------------------------------------------
# 8. Save summary
# --------------------------------------------------

summary = {
    "total_documents": int(len(df)),
    "total_errors": int(len(errors)),
    "false_negatives": int(len(fn)),
    "false_positives": int(len(fp)),
    "false_negative_models": {
        str(k): int(v)
        for k, v in fn["model"].value_counts().items()
    },
    "false_positive_sources": {
        str(k): int(v)
        for k, v in fp["source"].value_counts().items()
    }
}

with open(output_dir / "error_analysis_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("ERROR ANALYSIS COMPLETED")
print("=" * 70)

print("\nResults saved in:", output_dir)
