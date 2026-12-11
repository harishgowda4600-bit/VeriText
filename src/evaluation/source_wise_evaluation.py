
import json
import pandas as pd
from pathlib import Path

from config import TEST_FILE, OUTPUT_DIR

print("=" * 70)
print("AI-SOURCE-WISE ROBUSTNESS EVALUATION")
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
# 2. Verify row alignment with processed test data
# --------------------------------------------------

processed_path = OUTPUT_DIR / "processed" / "test.parquet"
processed_df = pd.read_parquet(processed_path)

if len(df) != len(processed_df):
    raise ValueError("Raw and processed test row counts do not match!")

if not df["text"].equals(processed_df["text"]):
    raise ValueError(
        "Text order mismatch! Cannot safely attach predictions."
    )

if not df["label"].equals(processed_df["label"]):
    raise ValueError("Test labels do not match!")

# --------------------------------------------------
# 3. Load final test predictions
# --------------------------------------------------

prediction_path = (
    OUTPUT_DIR / "evaluation" / "final_test" / "test_predictions.csv"
)

predictions = pd.read_csv(prediction_path)

required_columns = [
    "actual_label",
    "predicted_label",
    "ai_probability"
]

for column in required_columns:
    if column not in predictions.columns:
        raise ValueError(
            f"Missing prediction column: {column}. "
            f"Available columns: {list(predictions.columns)}"
        )

if len(predictions) != len(df):
    raise ValueError("Prediction count does not match test documents!")

if not (
    predictions["actual_label"].astype(int).reset_index(drop=True)
    .equals(df["label"].astype(int).reset_index(drop=True))
):
    raise ValueError("Prediction labels do not match test labels!")

# Attach predictions to metadata
df["predicted_label"] = predictions["predicted_label"].astype(int)
df["ai_probability"] = predictions["ai_probability"].astype(float)

print("\nPrediction and metadata alignment verified.")
print("Total documents:", len(df))

# --------------------------------------------------
# 4. AI model-wise evaluation
# --------------------------------------------------

ai_df = df[df["label"] == 1].copy()

ai_results = []

for model_name, group in ai_df.groupby("model", dropna=False):

    total = len(group)
    correctly_detected = (group["predicted_label"] == 1).sum()
    missed = (group["predicted_label"] == 0).sum()

    detection_rate = correctly_detected / total * 100

    ai_results.append({
        "AI_Model": model_name,
        "Total_Documents": total,
        "Correctly_Detected": int(correctly_detected),
        "Missed_As_Human": int(missed),
        "Detection_Rate_Percent": round(detection_rate, 2),
        "Average_AI_Probability": round(
            group["ai_probability"].mean(), 4
        )
    })

ai_results_df = pd.DataFrame(ai_results)

# --------------------------------------------------
# 5. Human source-wise false-positive evaluation
# --------------------------------------------------

human_df = df[df["label"] == 0].copy()

human_results = []

for source_name, group in human_df.groupby("source", dropna=False):

    total = len(group)
    false_positives = (group["predicted_label"] == 1).sum()
    correctly_detected = (group["predicted_label"] == 0).sum()

    false_positive_rate = false_positives / total * 100

    human_results.append({
        "Human_Source": source_name,
        "Total_Documents": total,
        "Correctly_Classified_As_Human": int(correctly_detected),
        "False_Positives": int(false_positives),
        "False_Positive_Rate_Percent": round(
            false_positive_rate, 2
        ),
        "Average_AI_Probability": round(
            group["ai_probability"].mean(), 4
        )
    })

human_results_df = pd.DataFrame(human_results)

# --------------------------------------------------
# 6. Save evaluation results
# --------------------------------------------------

output_dir = OUTPUT_DIR / "evaluation" / "source_wise"
output_dir.mkdir(parents=True, exist_ok=True)

ai_results_df.to_csv(
    output_dir / "ai_model_wise_results.csv",
    index=False
)

human_results_df.to_csv(
    output_dir / "human_source_wise_results.csv",
    index=False
)

results = {
    "ai_model_wise": ai_results,
    "human_source_wise": human_results
}

with open(output_dir / "source_wise_results.json", "w") as file:
    json.dump(results, file, indent=4)

# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n" + "=" * 70)
print("AI MODEL-WISE DETECTION RESULTS")
print("=" * 70)

print(ai_results_df.to_string(index=False))

print("\n" + "=" * 70)
print("HUMAN SOURCE-WISE FALSE POSITIVE RESULTS")
print("=" * 70)

print(human_results_df.to_string(index=False))

print("\n" + "=" * 70)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nResults saved in:", output_dir)
