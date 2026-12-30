from pathlib import Path
import warnings
import numpy as np

RUN_ON_COLAB = False

NOT_FOUND_SYMBOL = -1

FRAME_RATE = 120
warning_str = f"Frame rate is set to {FRAME_RATE}, make suer it is true"
warnings.warn(warning_str)
FRAME_DURATION = 1 / FRAME_RATE


SHOW_VID_DURING_PROCESSING = False    # whether to show the video processed during the processing
GAP_TOL = 15                         # frames of missed detection tolerated inside one attempt
END_MARKER = 2                       # line's break character
MIN_POINTS_PER_BOTTLE = 150          # the minimum number of frames that need to be red to consider a bottle in the frame
MIN_POINTS_PER_HAND = 400            # the minimum number of frames that need to be blue to consider a hand in the frame
MOVED_ENOUGH_THRESHOLD = 150         # the minimum distance of the bottle between frames to count as moving enough
MAX_FRAME_MISSES_PER_VID = 400       # the maximum number of frames we allow ourselves to miss
MIN_ATTEMPT_DURATION_SECONDS = 0.3   # discard attempts shorter than this (0.25 s = 30 frames at 120 FPS)
MIN_FRAMES_PER_ATTEMPT = 30          # the minimum number of frames we need in an attempt to train on
MIN_DIST_BOTTLE_LEFT_HAND = 19000    # the minimum distance we consider the bottle outside the hand
MAX_DIFF_OF_VERTICAL_BOTTLE = 6      # the maximum number of pixel displacement we still consider the bottle vertical
MAX_FRAMES_IN_QUEUE = 50             # the maximum amount of frames we will save in a queue to spare our memory


if RUN_ON_COLAB:
    # ---------------- paths (Google Colab) ----------------
    LONG_VIDEOS_DIR = Path(r"/content/drive/MyDrive/Magdad/long_vids")
    SHORT_VIDEOS_DIR = Path(r"/content/drive/MyDrive/Magdad/short_vids")
    OUTPUT_CSV_DIR = Path(r"/content/drive/MyDrive/Magdad/data_dir")
    FINAL_CVS_DIR = Path(r"/content/drive/MyDrive/Magdad/finalCsv.csv")

    # this is where the program saves the live parameters it needs to return to work
    LIVE_PARAMETERS_DIR = Path(r"/content/drive/MyDrive/Magdad/live_parameters.json")
else:
    _base_dir = Path(__file__).resolve().parent
    print("-" * 200)
    print(f"base working directory = {_base_dir}")
    print("-" * 200)

    LONG_VIDEOS_DIR = _base_dir / r"long_videos_directory"
    SHORT_VIDEOS_DIR = _base_dir / r"short_videos_directory"
    OUTPUT_CSV_DIR = _base_dir / r"data_directories"
    FINAL_CVS_DIR = _base_dir / r"final_csv.csv"

    # this is where the program saves the live parameters it needs to return to work
    LIVE_PARAMETERS_DIR = _base_dir / r"live_parameters.json"

    # this is where the program saves the live parameters it needs to return to work
    LIVE_PARAMETERS_DIR = _base_dir / r"live_parameters.json"

# Define lower and upper red ranges in HSV
lower_red1 = np.array([0, 160, 20])
upper_red1 = np.array([15, 255, 255])
lower_red2 = np.array([150, 90, 20])
upper_red2 = np.array([179, 255, 255])

lower_blue = np.array([90, 100, 90])
upper_blue = np.array([110, 255, 180])