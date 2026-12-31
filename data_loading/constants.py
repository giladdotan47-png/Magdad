from pathlib import Path

_base_dir = Path(__file__).resolve().parent

TRAIN_SIZE = 0.8
VAL_SIZE = 0.2

LOAD_CAP_X = True
LOAD_CAP_Y = False
LOAD_CAP_Z = True

LOAD_BOTTLE_X = True
LOAD_BOTTLE_Y = False
LOAD_BOTTLE_Z = True

LOAD_DURATION = False

DATA_INPUT_SIZE = 4
LABELS_INPUT_SIZE = 1

TRAIN_DATA_FILENAME  = _base_dir / r"TrainData.csv"
TRAIN_DATA_FILENAME  = _base_dir / r"final_csv.csv"
VAL_DATA_FILENAME    = _base_dir / r"ValData.csv"
TEST_DATA_FILENAME   = _base_dir / r"TestData.csv"
NEW_DATA_FILENAME    = _base_dir / r"NewData.csv"

# the amount of data we save per frame
DATA_PER_FRAME = 7

MAX_DIFF_OF_VERTICAL_BOTTLE = 6