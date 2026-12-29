import os

# Base directory navigation (points to ml_pipeline/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "unified_dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "saved_model_checkpoints")

# Model parameters
MODEL_NAME = "roberta-base"
MAX_LEN = 192
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 6
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LABEL_SMOOTHING = 0.05
EARLY_STOPPING_PATIENCE = 2

# Classification labels
INTENT_LABELS = ["positive", "neutral", "negative", "spam", "toxic"]
NUM_LABELS = len(INTENT_LABELS)

LABEL_TO_ID = {name: i for i, name in enumerate(INTENT_LABELS)}
ID_TO_LABEL = {i: name for i, name in enumerate(INTENT_LABELS)}

