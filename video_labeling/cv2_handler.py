import cv2
import bottle_detection_api.bottle_detection as detectionAPI
from static_values import *
import numpy as np

last_mean_mask = (-1, -1)

def load_frames_for_vid(vid_path):
    cap = cv2.VideoCapture(str(vid_path))

    # making sure it had opened
    if not cap.isOpened():
        print(f"Error: Could not open video \"{vid_path}\"")
        exit()

    return cap

def get_dimensions(cap):
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

def save_short_vid_processed_data(frames_detections : list, label : float, long_vid_path : Path, short_vid_number : int):
    # constructing the sub-filename
    filename = long_vid_path.name[:-4]
    filename = OUTPUT_CSV_DIR / (filename + "-" + str(short_vid_number) + ".csv")

    # (list)[frames (tuple) : (<bottle pos>, <cap pos>, <duration)]

    # opening a new file
    print(f"saving to: {filename}")
    with open(filename, "w") as file:
        file.write(str(filename) + ",")
        file.write(str(label) + ",")

        for frame in frames_detections:
            for param in range(7):
                file.write(str(frame[param]) + ",")

        file.write(str(END_MARKER))

def mask_red(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Normalize only the L-channel to [0, 255]
    l_norm = cv2.normalize(l, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # Merge channels back and convert to BGR
    merged = cv2.merge((l_norm, a, b))
    img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    #cv2.imshow("b", cv2.resize(img, (300, 300)))

    # Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define lower and upper red ranges in HSV
    # Range 1: 0 to 10
    lower_red1 = np.array([0, 170, 20])
    upper_red1 = np.array([7, 255, 255])

    # Range 2: 170 to 179
    lower_red2 = np.array([160, 170, 20])
    upper_red2 = np.array([179, 255, 255])

    # Create masks and combine them
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    return cv2.medianBlur(mask, 7)

def get_mean_mask(mask):
    # Returns coordinates in (row, col) -> (y, x) order
    coords = np.argwhere(mask > 0)

    if coords.size > 0:
        cy, cx = coords.mean(axis=0)
        mean_coord = (cx, cy)  # Flip to standard OpenCV (x, y) format
    else:
        mean_coord = (-1, -1)

    return mean_coord

def dist(point0, point1):
    return (point0[0] - point1[0]) ** 2 + (point0[1] - point1[1]) ** 2

def moved_enough(frame, prev_frame):
    global last_mean_mask
    red_mask = mask_red(frame)
    prev_red_mask = mask_red(prev_frame)

    red_mean = get_mean_mask(red_mask)
    prev_red_mean = get_mean_mask(prev_red_mask)

    if red_mean == (-1, -1):
        red_mean = last_mean_mask
    if prev_red_mean == (-1, -1):
        prev_red_mean = last_mean_mask

    last_mean_mask = red_mean

    #print(dist(red_mean, prev_red_mean))

    return dist(red_mean, prev_red_mean) > MOVED_ENOUGH_THRESHOLD


def is_bottle_in_frame(frame):
    red_mask = mask_red(frame)
    #red_mean = get_mean_mask(red_mask)
    #cv2.circle(red_mask, (int(red_mean[0]), int(red_mean[1])), radius=20, color=(100, 100, 100), thickness=40)
    #cv2.imshow("c", cv2.resize(red_mask, (300, 300)))
    # Count the non-zero (white) pixels in the mask
    red_pixel_count = cv2.countNonZero(red_mask)
    return red_pixel_count > MIN_POINTS_PER_BOTTLE

    #r = detectionAPI.find_bottle(frame)
    #return r["found"]


def save_short_vid(frames, long_vid_path : Path, short_vid_number : int):
    # constructing the sub-filename
    output_path = long_vid_path.name[:-4]
    output_path = SHORT_VIDEOS_DIR / (output_path + "-" + str(short_vid_number) + ".mp4")
    fps = float(FRAME_RATE)

    # 1. Extract height and width, then swap them to (width, height) for OpenCV
    height, width = frames[0].shape[:2]
    frame_size = (width, height)

    # 2. Initialize VideoWriter (use 'mp4v' for .mp4 or 'XVID' for .avi)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

    # 3. Write each frame and release the writer
    for frame in frames:
        out.write(frame)

    out.release()