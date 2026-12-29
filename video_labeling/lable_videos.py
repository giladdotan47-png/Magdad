# import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from static_values import *
import bottle_detection_api.bottle_detection as detectionAPI
from live_parameters_handler import liveParametersHandler as LPH_API
import cv2_handler
import threading

frames_queue = {}
queue_mutex = threading.Lock()
finished_loading_frames = False

def sgn(x):
    return (x > 0) - (x < 0)

def get_long_videos_names() -> list:
    return sorted(
        p for p in LONG_VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    )

def preprocess_filter(frames : list):
    # filter out videos which are too short
    if len(frames) * FRAME_DURATION < MIN_ATTEMPT_DURATION_SECONDS:
        print("too short")
        return False

    # filter out videos with too few frames
    if len(frames) < MIN_FRAMES_PER_ATTEMPT:
        print("too few frames")
        return False

    return True

def postprocess_filter(frames_detections : list):
    # filter out videos which have too many misses detections
    missed_frames_counter = 0
    for frame in frames_detections:
        if frame[0] == NOT_FOUND_SYMBOL:
            missed_frames_counter += 1

    if missed_frames_counter > MAX_FRAME_MISSES_PER_VID:
        print(f"too many frames missed: {missed_frames_counter}")
        return []

    return frames_detections

def frame_reader(cap):
    frame_idx = -1
    can_write = True
    while True:
        while True:
            ret, frame = cap.read()
            frame_idx += 1

            if not ret:
                cap.release()
                queue_mutex.release()
                finished_loading_frames = True
                return True

            while not can_write:
                queue_mutex.acquire()

                if len(frames_queue.keys()) < MAX_FRAMES_IN_QUEUE:
                    can_write = True

                queue_mutex.release()

            queue_mutex.acquire()
            frames_queue[frame_idx] = frame

            if len(frames_queue.keys()) >= MAX_FRAMES_IN_QUEUE:
                can_write = False

            queue_mutex.release()

def detect_from_long_vid(vid_path : Path, cap, vid_width, vid_height):
    # check if we need to continue from last frame detected:
    if LPH_API.check_if_video_stopped_while_running(vid_path.name):
        state = LPH_API.load_long_vid_state(vid_path.name)

        skip = state["skip"]
        short_vid_number = state["short_vid_number"]

        short_vid_number = short_vid_number + 1
        print(f"returning to frame No. {skip} with short clip No. {short_vid_number}")
    else:
        skip = 0
        short_vid_number = 0

        # making sure to return to this video if we stop in the middle
        LPH_API.add_stopped_while_running_video(vid_path.name)

    frame_idx = -1

    short_vid_recorder = []
    short_vid_detected = []

    bottle_in_hand = False
    in_between = True
    miny = 3000

    finished_loading_frames = False

    frames_thread = threading.Thread(
        target=frame_reader,
        args=(cap,)
    )
    frames_thread.start()

    frame = None
    flips = 0
    current_sign = None

    while True:
        if finished_loading_frames:
            return True

        frame_loaded = False
        #ret, frame = cap.read()

        #if not ret:
        #    cap.release()
        #    return True

        frame_idx += 1

        while not frame_loaded:
            queue_mutex.acquire()

            if frame_idx in frames_queue.keys():
                frame = frames_queue[frame_idx]
                frames_queue.pop(frame_idx, None)
                frame_loaded = True

            queue_mutex.release()

        # skipping frames we already proccessed
        if frame_idx < skip:
            if frame_idx % 1000 == 0:
                print(frame_idx)
            continue

        # dividing videos by the gaps for detection
        # we say that there is a bottle in the video if there is enough red
        # we start counting the gap if we don't find a bottle

        if frame_idx % 50 == 0:
            print(f"frame No. {frame_idx}, miny = {miny}, bottle_in_hand = {bottle_in_hand}, in_between = {in_between}")

        detected = detectionAPI.find_bottle(frame)
        print(detected)
        blue_mean = cv2_handler.get_mean_blue(frame)
        detected_hand = cv2_handler.is_glove_in_frame(frame)

        if (bottle_in_hand and detected and detected["found"] and detected_hand and
                cv2_handler.dist(blue_mean, detected["bottle_center"]) > MIN_DIST_BOTTLE_LEFT_HAND):
            short_vid_number += 1
            bottle_in_hand = False

            short_vid_recorder = []
            short_vid_detected = []

            print("started recording")

            current_sign = sgn(detected["bottle_center"][0] - detected["cap_center"][0])

        if detected and detected["found"] and bottle_in_hand == False and in_between == False and cv2_handler.dist(blue_mean, detected["bottle_center"]) < MIN_DIST_BOTTLE_LEFT_HAND:
            print("restarted recording - false start")
            short_vid_recorder = []
            short_vid_detected = []
            bottle_in_hand = True

        if (not bottle_in_hand) and (not in_between) and detected and detected["found"]:
            short_vid_recorder.append(frame)
            short_vid_detected.append((float(detected["bottle_center"][0]) / float(vid_width), 0, float(detected["bottle_center"][1] / float(vid_height)),
                                       float(detected["cap_center"][0]) / float(vid_width), 0, float(detected["cap_center"][1] / float(vid_height)),
                                       FRAME_DURATION))
            if current_sign != sgn(detected["bottle_center"][0] - detected["cap_center"][0]):
                current_sign = sgn(detected["bottle_center"][0] - detected["cap_center"][0])
                flips += 1
        elif (not bottle_in_hand) and (not in_between):
            short_vid_recorder.append(frame)
            short_vid_detected.append((float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                       float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                       FRAME_DURATION))

            if current_sign != sgn(detected["bottle_center"][0] - detected["cap_center"][0]):
                current_sign = sgn(detected["bottle_center"][0] - detected["cap_center"][0])
                flips += 1

        if detected and detected["found"] and (not bottle_in_hand) and (not in_between):
            x_bottle = detected["bottle_center"][0]
            y_bottle = detected["bottle_center"][1]
            x_cap = detected["cap_center"][0]

            miny = min(miny, y_bottle)
            # finding verticality
            basic_needs = len(short_vid_detected) * FRAME_DURATION > MIN_ATTEMPT_DURATION_SECONDS \
                          and len(short_vid_detected) > MIN_FRAMES_PER_ATTEMPT

            successful_throw = (flips == 2
                                and y_bottle > 350)
            vid_too_long = len(short_vid_detected) > 120
            if ((successful_throw or y_bottle > 650) and basic_needs) or vid_too_long:
                label = y_bottle
                # filtering out invalid frames
                short_vid_detected = postprocess_filter(short_vid_detected)
                if vid_too_long:
                    print("vid too long")
                elif miny > 350:
                    print("didn't go high enough - didn't flipped")
                elif y_bottle > 650:
                    print("didn't go straight,", abs(x_bottle - x_cap))
                elif short_vid_detected == []:
                    print("vid didn't pass")
                else:
                    # saving the results
                    cv2_handler.save_short_vid_processed_data(short_vid_detected, label, vid_path, short_vid_number)
                    cv2_handler.save_short_vid(short_vid_recorder, vid_path, short_vid_number)

                short_vid_recorder = []
                short_vid_detected = []
                in_between = True
                miny = 3000

        if in_between:
            LPH_API.save_checkpoint(vid_path.name, frame_idx, short_vid_number)

        if bottle_in_hand:
            LPH_API.save_checkpoint(vid_path.name, frame_idx - 2, short_vid_number)

        if (in_between and detected and detected["found"] and detected_hand and
                cv2_handler.dist(blue_mean, detected["bottle_center"]) < MIN_DIST_BOTTLE_LEFT_HAND):
            in_between = False
            bottle_in_hand = True

        if SHOW_VID_DURING_PROCESSING and frame_idx % 10 == 0:
            if detected and detected["found"] and detected_hand:
                cv2.circle(frame, center=(int(blue_mean[0]), int(blue_mean[1])), radius=50, color=(255, 0, 0), thickness=20)
                cv2.circle(frame, center=(int(detected["bottle_center"][0]), int(detected["bottle_center"][1])), radius=50, color=(0, 0, 255), thickness=20)
                frame = cv2.line(frame, (int(detected["bottle_center"][0]), int(detected["bottle_center"][1])),
                                 (int(detected["cap_center"][0]), int(detected["cap_center"][1])),
                                 (255, 0, 0), 3)
            cv2.imshow("a", cv2.resize(frame, (300, 300)))
            cv2.waitKey(1)

    cv2.destroyAllWindows()
    frames_thread.join()

def main():
    videos = get_long_videos_names()
    videos_remaining = []

    print(f"detected videos:")
    for vid in videos:
        print(vid.name)
        if not (vid.name in LPH_API.get_processed_long_videos()):
            videos_remaining.append(vid)

    print(f"\nremaining videos:")
    for vid in videos_remaining:
        print(vid.name)

    print("\n\n")

    for video in videos_remaining:
        # loading the video
        cap = cv2_handler.load_frames_for_vid(video)

        print(f"processing {video.name}")
        vid_width, vid_height = cv2_handler.get_dimensions(cap)
        print(f"vid's frame size: {vid_width}x{vid_height}")

        # detecting the bottle from each vid's frame and saving it
        #try:
        detect_from_long_vid(video, cap, vid_width, vid_height)
        #except: pass
        print(f"finished processing {video}")

        # marking that we finished processing this video
        LPH_API.add_processed_long_videos(video)

if __name__ == "__main__":
    main()