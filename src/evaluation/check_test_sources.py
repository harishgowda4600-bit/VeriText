
import pandas as pd
from config import TEST_FILE

print("=" * 65)
print("TEST DATASET SOURCE INSPECTION")
print("=" * 65)

df = pd.read_parquet(TEST_FILE)

# Keep only binary classification categories
df = df[df["text_type"].isin(["human_written", "ai_generated"])].copy()

# Remove missing and empty text
df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

# Remove duplicate text, matching preprocessing
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

# Convert labels
df["label"] = df["text_type"].map({
    "human_written": 0,
    "ai_generated": 1
})

print("\nTOTAL FILTERED TEST DOCUMENTS:", len(df))

print("\n1. AI MODEL DISTRIBUTION")
ai_df = df[df["label"] == 1]

print(ai_df["model"].fillna("Unknown").value_counts().to_string())

print("\n2. HUMAN SOURCE DISTRIBUTION")
human_df = df[df["label"] == 0]

print(human_df["source"].fillna("Unknown").value_counts().to_string())

print("\n3. LABEL DISTRIBUTION")
print(df["label"].value_counts().to_string())

print("\n4. MISSING METADATA")
print("Missing model values:", ai_df["model"].isna().sum())
print("Missing source values:", human_df["source"].isna().sum())

print("\nInspection completed successfully!")
