import os, time
import cv2
from ultralytics import YOLO

FOLDER = os.path.dirname(os.path.abspath(__file__))

# convert (once)
YOLO(FOLDER + "/bottle_seg.pt").export(format="coreml", half=True, imgsz=640)  # creates bottle_seg.mlpackage

# the same frames for both models
frames = []
video = cv2.VideoCapture(FOLDER + "/new_videos/flip.mp4")
while True:
    ok, frame = video.read()
    if not ok:
        break
    frames.append(frame)

for name, model, device in [("pytorch on the gpu", YOLO(FOLDER + "/bottle_seg.pt"), "mps"),
                            ("core ml", YOLO(FOLDER + "/bottle_seg.mlpackage", task="segment"), "cpu")]:
    for frame in frames[:5]:
        model(frame, imgsz=640, verbose=False, device=device)  # warm up
    start = time.time()
    for frame in frames * 3:
        model(frame, imgsz=640, verbose=False, device=device)
    speed = 1000 * (time.time() - start) / (3 * len(frames))
    metrics = model.val(data=FOLDER + "/data/data.yaml", imgsz=640, device=device, plots=False, verbose=False)
    print(f"{name}: {speed:.1f} ms per frame ({1000 / speed:.0f} frames a second), mask mAP50-95 = {metrics.seg.map:.3f}")
