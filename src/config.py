# src/config.py
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Classes (must match folder names in data/raw/)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# Image / Training hyperparameters
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-3

# Split
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42