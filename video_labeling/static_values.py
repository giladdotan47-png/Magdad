from pathlib import Path
import warnings

RUN_ON_COLAB = False

NOT_FOUND_SYMBOL = -1

FRAME_RATE = 120
warning_str = f"Frame rate is set to {FRAME_RATE}, make suer it is true"
warnings.warn(warning_str)
FRAME_DURATION = 1 / FRAME_RATE


USE_SURE = False                     # also require result["sure"] to be truthy for a frame to count as "visible"
GAP_TOL = 15                         # frames of missed detection tolerated inside one attempt
END_MARKER = 2                       # line's break character
MIN_POINTS_PER_BOTTLE = 300          # the minimum number of frames that need to be red to consider a bottle in the frame
MOVED_ENOUGH_THRESHOLD = 300         # the minimum distance of the bottle between frames to count as moving enough
MAX_FRAME_MISSES_PER_VID = 15        # the maximum number of frames we allow ourselves to miss
MIN_ATTEMPT_DURATION_SECONDS = 0.4   # discard attempts shorter than this (0.25 s = 30 frames at 120 FPS)
MIN_FRAMES_PER_ATTEMPT = 50          # the minimum number of frames we need in an attempt to train on




if RUN_ON_COLAB:
    # ---------------- paths (Google Colab) ----------------
    raise NotImplementedError("Need to choose directories when working with colab")
    LONG_VIDEOS_DIR   = Path("/content/drive/MyDrive/Magdad/long_vids_GoPro")
    SHORT_VIDEOS_DIR  = Path(r"C:\Users\TLP\Desktop\magdad\video_labeling\short_videos_directory")
    OUTPUT_CSV_DIR    = Path("/content/drive/MyDrive/Magdad/GoPro_Labled_Data.csv")

    raise NotImplementedError("Need to choose directories when working with colab")
    # this is where the program saves the live parameters it needs to return to work
    LIVE_PARAMETERS_DIR = r"C:\Users\TLP\Desktop\magdad\video_labeling\live_parameters.json"
else:
    LONG_VIDEOS_DIR   = Path(r"C:\Users\TLP\Desktop\magdad\video_labeling\long_videos_directory")
    SHORT_VIDEOS_DIR  = Path(r"C:\Users\TLP\Desktop\magdad\video_labeling\short_videos_directory")
    OUTPUT_CSV_DIR    = Path(r"C:\Users\TLP\Desktop\magdad\video_labeling\data_directories")

    # this is where the program saves the live parameters it needs to return to work
    LIVE_PARAMETERS_DIR = r"C:\Users\TLP\Desktop\magdad\video_labeling\live_parameters.json"


MOVE_WINDOW = 5          # compare the bottle position to N frames ago
MOVE_PX = 8              # displacement (pixels) over MOVE_WINDOW frames that counts as "moving"
MIN_MOVING_FRAMES = 10   # an attempt needs at least this many moving frames
PAD_START = 5            # extra frames kept before the first movement
PAD_END = 10             # extra frames kept after the last movement