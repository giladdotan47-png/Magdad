from static_values import *
import json

class LiveParametersHandler:
    """
    this is the handler for the live parameters
    these parameters are parameters whe change while running the program
    and want to save for future runs


    the fields we will be using:

    processed_long_videos : (list) a list of the long videos we already processed
    stopped_videos_names  : (list) a list of the long videos stopped in the middle
    videos_checkpoints    : (dict) a dictionary of where we stopped in each long video
                            the key is the video's name (str), the value is a list as following:
                            {
                            "last_skip" (str) : (int) the frame number to continue from,
                            "last_short_vid_number" (str) : (str) the last short video number recorded
                            }
    """

    _jdata = None
    def __init__(self):
        with open(LIVE_PARAMETERS_DIR, "r", encoding="utf-8") as file:
            self._jdata = json.load(file)

        print("-" * 50)
        print("loaded live parameters:")
        print(self._jdata)
        print("-" * 50)

    def _update_file(self):
        data_json_format = json.dumps(self._jdata)
        print(data_json_format, type(data_json_format))
        with open(LIVE_PARAMETERS_DIR, "w", encoding="utf-8") as file:
            file.write(data_json_format)

    def get_processed_long_videos(self) -> list:
        return self._jdata["processed_long_videos"]

    def add_processed_long_videos(self, processed_long_vid_name) -> bool:
        if not (str(processed_long_vid_name) in self._jdata["processed_long_videos"]):
            self._jdata["processed_long_videos"].append(str(processed_long_vid_name))

        self._update_file()
        print(f"added '{processed_long_vid_name}' to 'processed_long_videos' successfully")

        # removing from stopped in the middle videos
        if processed_long_vid_name in self._jdata["stopped_videos_names"]:
            self._jdata["stopped_videos_names"].remove(processed_long_vid_name)

        return True

    def save_checkpoint(self, long_vid_name : str, frame_number : int, short_vid_number : str) -> bool:
        if not long_vid_name in self._jdata["videos_checkpoints"].keys():
            self._jdata["videos_checkpoints"][long_vid_name] = {}

        self._jdata["videos_checkpoints"][long_vid_name]["last_skip"] = frame_number
        self._jdata["videos_checkpoints"][long_vid_name]["last_short_vid_number"] = short_vid_number
        self._update_file()
        return True

    def add_stopped_while_running_video(self, vid_name) -> bool:
        if not (str(vid_name) in self._jdata["stopped_videos_names"]):
            self._jdata["stopped_videos_names"].append(str(vid_name))
        return True

    def check_if_video_stopped_while_running(self, vid_name : str):
        if vid_name in self._jdata["stopped_videos_names"]: return True
        return False

    def get_last_processed_frame(self, vid_name : str):
        """
        returns the frame to return to, if there is none, returns 0
        """
        if vid_name in self._jdata["videos_checkpoints"].keys():
            return self._jdata["videos_checkpoints"][vid_name]
        else:
            return 1

    def load_long_vid_state(self, vid_name : str) -> dict:
        """
        this function loads the state of a video of which we stopped in the middle
        we return a dictionary with the following items:

        "skip" : (int) the frame number to jump to
        "short_vid_number" : (int) the number of the last short clip saved
        """

        last_state = {}
        last_state["skip"]              = self._jdata["videos_checkpoints"][vid_name]["last_skip"]
        last_state["short_vid_number"]  = self._jdata["videos_checkpoints"][vid_name]["last_short_vid_number"]

        return last_state

liveParametersHandler = LiveParametersHandler()