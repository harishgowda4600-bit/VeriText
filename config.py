from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# Dataset files
TRAIN_FILE = DATASET_DIR / "train-00000-of-00001.parquet"
VALIDATION_FILE = DATASET_DIR / "val-00000-of-00001.parquet"
TEST_FILE = DATASET_DIR / "test-00000-of-00001.parquet"

# Classification configuration
NUM_LABELS = 2
RANDOM_SEED = 42
