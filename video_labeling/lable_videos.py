import cv2

from static_values import *
import bottle_detection_api.bottle_detection as detectionAPI
from live_parameters_handler import liveParametersHandler as LPH_API
import cv2_handler

def get_long_videos_names() -> list:
    return sorted(
        p for p in LONG_VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    )

def remove_not_sures_frames(bottle_positions, cap_positions, model_sures):
    """
    this function removes all the frames where the detection is not 100% accurate and replace with -1
    """
    raise NotImplementedError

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

def find_label(frames_detections):
    """
    this function gets a processed video and finds the right height to predict
    this function returns the cutted frames and then the right label
    """

    # (list)[frames (tuple) : (<bottle pos>, <cap pos>, <duration)]

    # find the right height from the end
    for i in range(1, len(frames_detections) + 1):
        frame = frames_detections[len(frames_detections) - i]
        x_bottle = frame[0]
        x_cap = frame[3]

        # finding verticality
        if abs(x_bottle - x_cap) < MAX_DIFF_OF_VERTICAL_BOTTLE:
            frames_detections = frames_detections[:- i + 1]
            return frames_detections, frame[2]

def detect_from_short_vid(long_vid_path, frames, short_vid_number):
    """
    this function detects the bottle in each short clip of a throw
    and saves it in the right format
    """

    if not preprocess_filter(frames):
        print("vid didn't pass")
        return False

    # we save in the following format:
    # (list)[frames (tuple) : (<bottle pos>, <cap pos>, <duration)]
    frames_detections = []

    # making detections for each frame
    frame_idx = -1
    bottle_in_hand = True
    final_frames = []

    label = -1

    for frame in frames:
        frame_idx += 1
        print(f"{frame_idx} / {len(frames)}")

        blue_mean = cv2_handler.get_mean_blue(frame)

        # detecting the frames from each short vid
        detected = detectionAPI.find_bottle(frame)

        if detected and detected["found"]:
            img = cv2.line(frame, (int(detected["bottle_center"][0]), int(detected["bottle_center"][1])),
                           (int(detected["cap_center"][0]), int(detected["cap_center"][1])),
                           (255, 0, 0), 3)
            cv2.imshow("frame", cv2.resize(img, (300, 300)))
            cv2.waitKey(10)
            print(detected)
        if (bottle_in_hand and detected and detected["found"] and
                cv2_handler.dist(blue_mean, detected["bottle_center"]) > MIN_DIST_BOTTLE_LEFT_HAND):
            bottle_in_hand = False

        if (not bottle_in_hand) and detected and detected["found"]:
            final_frames.append(frame)
            if USE_SURE and not bool(detected["sure"]):
                frames_detections.append((float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                          float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                          FRAME_DURATION))
            else:
                frames_detections.append((float(detected["bottle_center"][0]), 0, float(detected["bottle_center"][1]),
                                          float(detected["cap_center"][0]), 0, float(detected["cap_center"][1]),
                                          FRAME_DURATION))

                x_bottle = detected["bottle_center"][0]
                y_bottle = detected["bottle_center"][1]
                x_cap = detected["cap_center"][0]

                # finding verticality
                if abs(x_bottle - x_cap) < MAX_DIFF_OF_VERTICAL_BOTTLE and y_bottle > 450:
                    label = y_bottle
                    # filtering out invalid frames
                    frames_detections = postprocess_filter(frames_detections)
                    if frames_detections == []:
                        print("vid didn't pass")
                        return False

                    # classifying the label
                    # frames_detections, label = find_label(frames_detections)

                    # saving the results
                    cv2_handler.save_short_vid_processed_data(frames_detections, label, long_vid_path, short_vid_number)
                    cv2_handler.save_short_vid(final_frames, long_vid_path, short_vid_number)
                    print("video saved\n\n\n")

                    cv2.destroyAllWindows()
                    return True
        elif not bottle_in_hand:
            final_frames.append(frame)
            frames_detections.append((float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                      float(NOT_FOUND_SYMBOL), 0, float(NOT_FOUND_SYMBOL),
                                      FRAME_DURATION))
        else:
            print("bottle in hand -> not recording")

    # filtering out invalid frames
    frames_detections = postprocess_filter(frames_detections)
    if frames_detections == []:
        print("vid didn't pass")
        return False

    # classifying the label
    #frames_detections, label = find_label(frames_detections)

    # saving the results
    cv2_handler.save_short_vid_processed_data(frames_detections, label, long_vid_path, short_vid_number)
    cv2_handler.save_short_vid(final_frames, long_vid_path, short_vid_number)
    print("video saved\n\n\n")

    cv2.destroyAllWindows()
    return True

def detect_from_long_vid(vid_path : Path, cap):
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

    last_gap_idx = skip
    last_frame_is_gap = True

    short_vid_recorder = []
    prev_frame = None

    vid_started = False
    vid_ended = True

    while True:
        ret, frame = cap.read()

        if not ret:
            cap.release()

        frame_idx += 1

        if frame_idx == 0:
            prev_frame = frame

        # skipping frames we already proccessed
        if frame_idx < skip:
            continue

        # dividing videos by the gaps for detection
        # we say that there is a bottle in the video if there is enough red
        # we start counting the gap if we don't find a bottle

        # pre-calculating to save time
        moved_enough = cv2_handler.moved_enough(frame, prev_frame)
        bottle_in_frame = cv2_handler.is_bottle_in_frame(frame)

        if frame_idx % 30 == 0:
            print(f"frame No. {frame_idx}, last_frame_is_gap = {last_frame_is_gap}, last_gap_idx = {last_gap_idx}",
                  bottle_in_frame, moved_enough)

        # detecting the start of the video
        if vid_ended and moved_enough and bottle_in_frame:
            print("started recording")
            vid_started = True
            vid_ended = False
            last_gap_idx = frame_idx

        # recording the frames if the video had started
        if vid_started:
            short_vid_recorder.append(frame)

        if (last_frame_is_gap and (frame_idx - last_gap_idx) > GAP_TOL and vid_started):
            # removing the gap
            short_vid_recorder = short_vid_recorder[:-(frame_idx - last_gap_idx)]
            print(f"starting to process video No. {short_vid_number} of length {len(short_vid_recorder)}")

            detect_from_short_vid(vid_path, short_vid_recorder, short_vid_number)

            # starting to process the short_video
            short_vid_number += 1

            # saving checkpoint
            LPH_API.save_checkpoint(vid_path.name, frame_idx, short_vid_number)

            last_gap_idx = frame_idx
            vid_started = False
            vid_ended = True

        # if the video had ended, we don't save the frames
        if (last_frame_is_gap and (frame_idx - last_gap_idx) > GAP_TOL) or vid_ended:
            short_vid_recorder = []
            vid_started = False
            vid_ended = True
            #print("cleared recording----------------------------------------------------------------------------")

        if bottle_in_frame and moved_enough:
            last_gap_idx = frame_idx
            last_frame_is_gap = False
        else:
            last_frame_is_gap = True

        #if frame_idx % 1 == 0:
        #    cv2.imshow("a", cv2.resize(frame, (300, 300)))
        #    cv2.waitKey(10)

        # saving the last frame
        prev_frame = frame

    cv2.destroyAllWindows()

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
        detect_from_long_vid(video, cap)

        # marking that we finished processing this video
        LPH_API.add_processed_long_videos(video)

if __name__ == "__main__":
    main()