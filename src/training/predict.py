
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import hstack, csr_matrix

from config import BASE_DIR
from src.features.linguistic_features import (
    extract_features as extract_linguistic_features
)


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

TFIDF_DIR = BASE_DIR / "outputs" / "tfidf_features"
MODEL_DIR = BASE_DIR / "models"

VECTORIZER_PATH = TFIDF_DIR / "tfidf_vectorizer.joblib"

RANDOM_FOREST_PATH = (
    MODEL_DIR / "random_forest_tfidf_linguistic.joblib"
)

SIGMOID_PATH = MODEL_DIR / "sigmoid_calibrator.joblib"


# ==================================================
# 2. LOAD TRAINED COMPONENTS (CACHED)
# ==================================================

@lru_cache(maxsize=1)
def load_components():

    required_files = [
        VECTORIZER_PATH,
        RANDOM_FOREST_PATH,
        SIGMOID_PATH
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    vectorizer = joblib.load(VECTORIZER_PATH)

    random_forest = joblib.load(RANDOM_FOREST_PATH)

    sigmoid_calibrator = joblib.load(SIGMOID_PATH)

    return vectorizer, random_forest, sigmoid_calibrator


# ==================================================
# 6. PREDICT ONE DOCUMENT
# ==================================================

def predict_text(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Please enter some text to analyze."
        )

    # Count words
    word_count = len(text.split())

    # Minimum 30-word validation
    if word_count < 30:

        return {

            "prediction": "Insufficient Text",

            "label": None,

            "ai_probability": None,

            "human_probability": None,

            "word_count": word_count,

            "character_count": len(text),

            "raw_ai_probability": None,

            "status": "insufficient_text",

            "message": (
                "Minimum 30 words are required for analysis."
            )
        }

    # Load trained components
    vectorizer, random_forest, sigmoid_calibrator = (
        load_components()
    )

    # TF-IDF features
    X_tfidf = vectorizer.transform([text])

    # Linguistic features
    feature_dict = extract_linguistic_features(text)

    feature_df = pd.DataFrame([feature_dict])

    X_linguistic = csr_matrix(
        feature_df.to_numpy(dtype=np.float32)
    )

    # Combine TF-IDF and linguistic features
    X_combined = hstack(
        [X_tfidf, X_linguistic],
        format="csr",
        dtype=np.float32
    )

    # Validate feature dimensions
    if X_combined.shape[1] != 10020:

        raise ValueError(
            f"Expected 10020 features, got {X_combined.shape[1]}"
        )

    # Original Random Forest probability for positive class (1 = AI-generated)
    positive_idx = int(np.where(random_forest.classes_ == 1)[0][0])
    raw_probability = float(
        random_forest.predict_proba(X_combined)[:, positive_idx][0]
    )

    # Sigmoid / Platt calibration (fit on logit-transformed probabilities)
    epsilon = 1e-6
    clipped_prob = np.clip(raw_probability, epsilon, 1.0 - epsilon)
    logit = float(np.log(clipped_prob / (1.0 - clipped_prob)))

    calibrated_probability = float(
        sigmoid_calibrator.predict_proba(np.array([[logit]]))[:, 1][0]
    )

    # Classification at 0.5 threshold
    prediction = int(calibrated_probability >= 0.5)

    # Final result
    result = {

        "prediction": (
            "AI-generated" if prediction == 1
            else "Human-written"
        ),

        "label": prediction,

        "ai_probability": round(
            float(calibrated_probability) * 100, 2
        ),

        "human_probability": round(
            (1 - float(calibrated_probability)) * 100, 2
        ),

        "word_count": word_count,

        "character_count": len(text),

        "raw_ai_probability": round(
            float(raw_probability) * 100, 2
        ),

        "status": "classified",

        "message": "Analysis completed successfully."

    }

    return result


# ==================================================
# 7. TEST FROM TERMINAL
# ==================================================

if __name__ == "__main__":

    print("=" * 55)

    print("AI TEXT DETECTION - PREDICTION TEST")

    print("=" * 55)

    sample_text = input(
        "\nEnter text to analyze:\n"
    )

    try:

        result = predict_text(sample_text)

        print("\n" + "=" * 55)

        print("DETECTION RESULT")

        print("=" * 55)

        for key, value in result.items():

            print(f"{key}: {value}")

        print("\nPrediction completed successfully!")

    except Exception as error:

        print("\nPrediction failed:", error)
