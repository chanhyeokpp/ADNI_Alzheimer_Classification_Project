from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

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
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
OPTIMIZER = "AdamW"
BASE_CHANNELS = 8
DROPOUT = 0.25
NUM_WORKERS = 0
USE_CLASS_WEIGHTS = True
PRETRAINED = False

# 2D slice pipeline
SLICE_DATA_DIR = PROJECT_ROOT / "ADNI_2D_Slices"
SLICE_AXIS = "coronal"
SLICE_POSITIONS = (
    0.35,
    0.3714,
    0.3929,
    0.4143,
    0.4357,
    0.4571,
    0.4786,
    0.50,
    0.5214,
    0.5429,
    0.5643,
    0.5857,
    0.6071,
    0.6286,
    0.65,
)
IMAGE_SIZE_2D = 224
BATCH_SIZE_2D = 16
EPOCHS_2D = 30
LEARNING_RATE_2D = 1e-4
STABLE_LEARNING_RATE_2D = 1e-5
WEIGHT_DECAY_2D = 1e-4
DROPOUT_2D = 0.30
PRETRAINED_2D = True
PMCI_WEIGHT_MULTIPLIER_2D = 1.5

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
CHECKPOINT_PATH_2D = OUTPUT_DIR / "best_model_2d.pth"
EVALUATION_DIR_2D = OUTPUT_DIR / "evaluation_2d"
GRADCAM_DIR_2D = OUTPUT_DIR / "gradcam_2d"
