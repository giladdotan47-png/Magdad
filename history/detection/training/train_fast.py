# trains the small, fast detection model again on the frames in the data folder next to this file (about 2 hours),
# for example after new frames were added. the result replaces models/detection_windows.pt.
# after it, run export_fast.py to make the mac version. make_fast.command does both.
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # a step the mac gpu cannot do runs on the cpu instead of stopping

import shutil
from ultralytics import YOLO

FOLDER = os.path.dirname(os.path.abspath(__file__))  # this folder
ROOT = os.path.dirname(os.path.dirname(FOLDER))      # the bottle_flips folder
HOURS = 2            # how long the training may take
DEVICE = "mps"       # the mac's gpu

student = YOLO(FOLDER + "/yolo26n-seg.pt")  # the smallest yolo26 segmentation model, before it knows our bottle

def show_accuracy(trainer):  # runs after every epoch, and once more at the end for the best model
    accuracy = round(trainer.metrics.get("metrics/mAP50-95(M)", 0), 3)
    if getattr(trainer, "finished", False):
        print("best model - mask accuracy (mAP50-95):", accuracy)
    else:
        print("epoch", trainer.epoch + 1, "- mask accuracy (mAP50-95):", accuracy)
    trainer.finished = trainer.stop
student.add_callback("on_fit_epoch_end", show_accuracy)

metrics = student.train(data=FOLDER + "/data/data.yaml", epochs=300, time=HOURS, patience=30, batch=16, workers=2,
                        degrees=180, flipud=0.5, device=DEVICE, project=FOLDER, name="run", exist_ok=True)

shutil.copy(FOLDER + "/run/weights/best.pt", ROOT + "/models/detection_windows.pt")
print(f"fast model: mask mAP50-95 = {metrics.seg.map:.3f} (mAP50 = {metrics.seg.map50:.3f})")
print("saved models/detection_windows.pt")
