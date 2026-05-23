from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Dataset
DATA_DIR = PROJECT_ROOT / "Clean_Nifti_Dataset"
CLASS_NAMES = ["sMCI", "pMCI"]
LABEL_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_LABEL = {idx: name for name, idx in LABEL_TO_INDEX.items()}
NUM_CLASSES = len(CLASS_NAMES)

# MRI preprocessing
TARGET_SHAPE = (128, 128, 128)

# Patient-level split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Training
BATCH_SIZE = 1
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
OPTIMIZER = "AdamW"
BASE_CHANNELS = 8
DROPOUT = 0.25
NUM_WORKERS = 0
USE_CLASS_WEIGHTS = True
PRETRAINED = False

# Conservative train-only augmentation for 3D MRI volumes.
USE_AUGMENTATION = True
INTENSITY_SCALE_RANGE = (0.90, 1.10)
INTENSITY_SHIFT_RANGE = (-0.05, 0.05)
GAUSSIAN_NOISE_STD = 0.01
MAX_TRANSLATION_VOXELS = 2
FLIP_PROBABILITY = 0.0

# Outputs
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_PATH = OUTPUT_DIR / "best_model.pth"
SPLIT_MANIFEST_PATH = OUTPUT_DIR / "split_manifest.csv"
HISTORY_PATH = OUTPUT_DIR / "history.json"
RUN_CONFIG_PATH = OUTPUT_DIR / "run_config.json"
TEST_PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
GRADCAM_DIR = OUTPUT_DIR / "gradcam"
