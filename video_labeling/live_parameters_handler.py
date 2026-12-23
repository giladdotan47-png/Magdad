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
    videos_checkpoints    : (dict) a list of where we stopped in each long video
    """

    _jdata = None
    def __init__(self):
        with open(LIVE_PARAMETERS_DIR, "r", encoding="utf-8") as file:
            self._jdata = json.load(file)

        print("-" * 50)
        print("loaded live parameters:")
        print(self._jdata)
        print("-" * 50)

    def get_processed_long_videos(self) -> list:
        return self._jdata["processed_long_videos"]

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

liveParametersHandler = LiveParametersHandler()