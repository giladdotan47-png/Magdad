from static_values import *
from live_parameters_handler import LiveParametersHandler
import cv2


def get_long_videos_names() -> list:
    return sorted(
        p for p in LONG_VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
    )

def remove_not_sures_frames(bottle_positions, cap_positions, model_sures):
    """
    this function removes all the frames where the detection is not 100% accurate and replace with -1
    """
    pass

def detect_from_long_vid(video):
    if cont:
        # Filter individual flip attempts by their detected segment duration.
        # The duration includes PAD_START/PAD_END frames added by find_attempts.
        segments = []
        for attempt_start, attempt_end in all_segments:
            attempt_duration = (attempt_end - attempt_start + 1) / FRAME_RATE
            if attempt_duration < MIN_ATTEMPT_DURATION_SECONDS:
                n_short_attempts += 1
                print(
                    f"  SKIPPED short attempt: frames {attempt_start}-{attempt_end}, "
                    f"duration={attempt_duration:.3f}s "
                    f"(< {MIN_ATTEMPT_DURATION_SECONDS:.3f}s)"
                )
                continue
            segments.append((attempt_start, attempt_end))

        upright = infer_upright_sign(valid, bottle, capc)
        print(f"  {len(segments)} attempts kept out of {len(all_segments)} "
              f"(upright bottle = cap has the "
              f"{'larger' if upright > 0 else 'smaller'} z)")

        dropped_here = 0
        for n, (s, e) in enumerate(segments, start=1):
            name = f"{video.stem}_{n:03d}"
            k = find_label_frame(valid, bottle, capc, s, e, upright)
            if n <= NUM_CLIPS_TO_SAVE:
                save_signal_plot(video, n, s, e, k, valid, bottle, capc, upright)
            # Keep only attempts with a label frame and at least one usable input frame before it.
            if k is None or k <= s or not np.any(valid[s:k]):
                dropped_here += 1
                continue

            # The label uses the same frame-relative scale as every input coordinate.
            z_pred = norm(bottle[k][1], frame_height)
            if not 0 <= z_pred <= 1:
                n_out_of_range += 1
            frame_number = k - s + 1  # 1-based, counted from the start of the attempt

            rows.append(attempt_row(
                name, z_pred, frame_number, s, k, valid, bottle, capc,
                frame_width, frame_height
            ))
            segment_log.append([name, video.name, s, e, k])
        if dropped_here:
            print(f"  {dropped_here} attempts dropped (no label frame found)")
        n_dropped += dropped_here

        if NUM_CLIPS_TO_SAVE > 0:
            write_clips(video, segments, NUM_CLIPS_TO_SAVE)

    if not rows:
        sys.exit("No labeled attempts - try lowering MOVE_PX / MIN_OFFSET_PX, setting USE_SURE = False, "
                 "or setting UPRIGHT_SIGN by hand (+1 / -1)")

    print(
        f"\nSaved {len(rows)} rows to {OUTPUT_CSV}; "
        f"{n_short_attempts} short attempts filtered; "
        f"{n_dropped} attempts dropped because no usable label was found."
    )
    if n_out_of_range:
        print(f"Note: {n_out_of_range} label z coordinates fall outside 0-1 "
              "(the detected bottle center is outside the frame's vertical pixel bounds).")

    if USE_SURE:
        bottle_positions, cap_positions = remove_not_sures_frames(bottle_positions, cap_positions, model_sures)

def main():
    videos = get_long_videos_names()
    print(f"detected videos = {videos}")

    # removing all the long videos we already processed
    videos = videos[:videos.index(LiveParametersHandler.get_last_long_video_processed())]
    print(f"remaining videos = {videos}")

    for video in videos:
        # loading the video
        cap = cv2.VideoCapture(str(video))

        # making sure it had opened
        if not cap.isOpened():
            print(f"Error: Could not open video \"{video}\"")
            exit()

        print(f"{video.name}")
        vid_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"vid's frame size: {vid_width}x{vid_height}")

        # detecting the bottle from each vid's frame and saving it
        detect_from_long_vid(video)

if __name__ == "__main__":
    main()