
import pandas as pd
from config import TEST_FILE, OUTPUT_DIR

print("=" * 70)
print("CLASS-WISE DOCUMENT LENGTH ERROR ANALYSIS")
print("=" * 70)

# Load test data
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

# Load processed data and predictions
processed = pd.read_parquet(
    OUTPUT_DIR / "processed" / "test.parquet"
)

predictions = pd.read_csv(
    OUTPUT_DIR / "evaluation" / "final_test" /
    "test_predictions.csv"
)

# Verify alignment
if not df["text"].equals(processed["text"]):
    raise ValueError("Text order mismatch!")

if not df["label"].equals(processed["label"]):
    raise ValueError("Label mismatch!")

if len(df) != len(predictions):
    raise ValueError("Prediction count mismatch!")

if not (
    df["label"].astype(int).reset_index(drop=True)
    .equals(predictions["actual_label"].astype(int).reset_index(drop=True))
):
    raise ValueError("Prediction alignment mismatch!")

df["predicted_label"] = predictions["predicted_label"].astype(int)

# Calculate word count
df["word_count"] = df["text"].str.split().str.len()

# Assign length groups
df["length_group"] = pd.cut(
    df["word_count"],
    bins=[0, 100, 300, 600, float("inf")],
    labels=["Short", "Medium", "Long", "Very Long"],
    include_lowest=True
)

# Calculate errors separately for AI and Human documents
results = []

for actual_label, class_name in [
    (1, "AI-generated"),
    (0, "Human-written")
]:

    class_df = df[df["label"] == actual_label]

    for length, group in class_df.groupby(
        "length_group", observed=False
    ):

        total = len(group)

        if actual_label == 1:
            errors = (group["predicted_label"] == 0).sum()
            error_name = "False Negatives"
        else:
            errors = (group["predicted_label"] == 1).sum()
            error_name = "False Positives"

        error_rate = errors / total * 100 if total else 0

        results.append({
            "Class": class_name,
            "Length_Group": str(length),
            "Total_Documents": total,
            "Errors": int(errors),
            "Error_Type": error_name,
            "Error_Rate_Percent": round(error_rate, 2)
        })

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("ERROR RATE BY CLASS AND DOCUMENT LENGTH")
print("=" * 70)

print(results_df.to_string(index=False))

# Save results
output_dir = OUTPUT_DIR / "evaluation" / "length_error_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output_dir / "length_error_rates.csv",
    index=False
)

print("\nResults saved in:", output_dir)
print("\nAnalysis completed successfully!")
