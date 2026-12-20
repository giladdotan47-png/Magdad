from pathlib import Path

RUN_ON_COLAB = True

raise NotImplementedError("Need to choose a location to save the state parameters to")
STATE_PARAMETERS_DIR = ""  # this is where the program saves the live parameters it needs to return to work

USE_SURE = True          # also require result["sure"] to be truthy for a frame to count as "visible"


if RUN_ON_COLAB:
    # ---------------- paths (Google Colab) ----------------
    LONG_VIDEOS_DIR = Path("/content/drive/MyDrive/Magdad/long_vids_GoPro")
    OUTPUT_CSV = Path("/content/drive/MyDrive/Magdad/GoPro_Labled_Data.csv")
else:
    raise NotImplementedError("need to place the directories")





GAP_TOL = 12             # frames of missed detection tolerated inside one attempt
MOVE_WINDOW = 5          # compare the bottle position to N frames ago
MOVE_PX = 8              # displacement (pixels) over MOVE_WINDOW frames that counts as "moving"
MIN_MOVING_FRAMES = 10   # an attempt needs at least this many moving frames
PAD_START = 5            # extra frames kept before the first movement
PAD_END = 10             # extra frames kept after the last movement
MIN_ATTEMPT_DURATION_SECONDS = 0.4  # discard attempts shorter than this (0.25 s = 30 frames at 120 FPS)