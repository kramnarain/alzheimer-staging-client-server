"""
Configuration for the Alzheimer's disease staging server.

Every setting has a default so that the server starts without any set-up. Values
that differ between machines can be overridden with environment variables.
Without trained checkpoints the server runs in DEMO mode, which returns a
clearly labelled placeholder so the pipeline can be exercised end to end.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# --- Checkpoints -----------------------------------------------------------
# Folder holding ckpt_<architecture>_<cohort>[_<plane>].pt files and the optional
# view_classifier.pt.
CKPT_DIR = os.environ.get("AD_CKPT_DIR", os.path.join(_HERE, "..", "checkpoints"))
DEPLOY_COHORT = os.environ.get("AD_COHORT", "adni")

# Used only when CKPT_DIR holds no matching checkpoint.
MODEL_NAME = os.environ.get("AD_MODEL", "mambad")
CHECKPOINT_PATH = os.environ.get(
    "AD_CHECKPOINT", os.path.join(CKPT_DIR, "ckpt_mambad_adni.pt"))

# --- Classes and model input -----------------------------------------------
NUM_CLASSES = 3
CLASS_NAMES = ["CN", "MCI", "AD"]          # index order used by the models
CLASS_LONG = {"CN": "Cognitively Normal",
              "MCI": "Mild Cognitive Impairment",
              "AD": "Alzheimer's Disease"}
IMG_SIZE = 224
NORM_MEAN = (0.485, 0.456, 0.406)          # ImageNet statistics, as in training
NORM_STD = (0.229, 0.224, 0.225)

# --- Deployment mode -------------------------------------------------------
# True: score with the MambAD checkpoint alone.
# False: score with the validation-weighted ensemble.
MAMBAD_ONLY = os.environ.get("AD_MAMBAD_ONLY", "0") == "1"
ENSEMBLE_TTA = True            # average with the horizontally flipped input
MAMBAD_PRIOR = 1.20            # weight multiplier for the MambAD member
WEIGHT_FLOOR_BACC = 0.30       # validation balanced accuracy giving zero weight

# --- Imaging plane ---------------------------------------------------------
MODEL_VIEW = "coronal"         # plane on which results are reported
CORONAL_ONLY_SCORING = True    # False routes each plane to its own checkpoint
USE_FILENAME_HINT = False      # file names are not a reliable plane label

# --- Confidence gate -------------------------------------------------------
CONF_THRESHOLD = 0.45          # minimum top-class probability
MARGIN_THRESHOLD = 0.10        # minimum gap between the two highest classes
OOD_SENDS_UNK = True           # uncertain results reach the stations as "UNK"

# --- Alert stations (optional serial hardware) -----------------------------
# Examples: "COM4" on Windows, "/dev/ttyACM0" on Linux. Empty disables a station.
MEGA1_PORT = os.environ.get("AD_MEGA1", "")     # local indicator
MEGA2_PORT = os.environ.get("AD_MEGA2", "")     # caregiver alert
SERIAL_BAUD = 115200

# --- Web server ------------------------------------------------------------
HOST = os.environ.get("AD_HOST", "127.0.0.1")   # local machine only by default
PORT = int(os.environ.get("AD_PORT", "5000"))
MAX_UPLOAD_MB = 20
