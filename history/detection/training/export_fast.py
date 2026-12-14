# makes the mac version (core ml) of models/detection_windows.pt, and compares the fast model with the big one
import os, shutil, time
import cv2
from ultralytics import YOLO

FOLDER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(FOLDER))  # the bottle_flips folder
MODELS = ROOT + "/models"

# convert: the export writes detection_windows.mlpackage, it is then renamed to detection_mac.mlpackage
YOLO(MODELS + "/detection_windows.pt").export(format="coreml", half=True, imgsz=640)
if os.path.exists(MODELS + "/detection_mac.mlpackage"):
    shutil.rmtree(MODELS + "/detection_mac.mlpackage")
shutil.move(MODELS + "/detection_windows.mlpackage", MODELS + "/detection_mac.mlpackage")

# the same frames for both models
frames = []
video = cv2.VideoCapture(ROOT + "/videos/120fps_first_segment_001.mp4")
while len(frames) < 200:
    ok, frame = video.read()
    if not ok:
        break
    frames.append(frame)

for name, file in [("big model ", ROOT + "/archive/big_detection_model/detection_big_mac.mlpackage"), ("fast model", MODELS + "/detection_mac.mlpackage")]:
    model = YOLO(file, task="segment")
    for frame in frames[:10]:
        model(frame, imgsz=640, verbose=False, device="cpu")  # warm up
    start = time.time()
    for frame in frames:
        model(frame, imgsz=640, verbose=False, device="cpu")
    speed = 1000 * (time.time() - start) / len(frames)
    metrics = model.val(data=FOLDER + "/data/data.yaml", imgsz=640, device="cpu", plots=False, verbose=False)
    print(f"{name}: {speed:.1f} ms per frame ({1000 / speed:.0f} frames a second), mask mAP50-95 = {metrics.seg.map:.3f}")
