import os
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = os.path.join(BASE_DIR, "data")
TRAIN_DATA_DIR = os.path.join(DATA_PATH, "train")
TEST_DATA_DIR  = os.path.join(DATA_PATH, "test")
VAL_DATA_DIR   = os.path.join(DATA_PATH, "val")
PLOT_DIR       = os.path.join(BASE_DIR, "plots")
REPORTS_DIR    = os.path.join(BASE_DIR, "reports")
MODEL_PATH     = os.path.join(BASE_DIR, "models", "pneumonia_detection_model.h5")