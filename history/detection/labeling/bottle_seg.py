import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # a step the mac gpu cannot do runs on the cpu instead of stopping

import glob, math, random, time
import cv2
import numpy as np
from ultralytics import YOLO, SAM
from ultralytics.models.sam import SAM2VideoPredictor

FOLDER = os.path.dirname(os.path.abspath(__file__))  # the folder this file is in
DATA = FOLDER + "/data"
TARGET = 0.85       # stop adding videos when the outlines match the teacher's this well on the check frames (mask mAP50-95)
CHECK_FRAMES = 15   # random check frames from every video
FINAL_HOURS = 8     # how long the final, long training may take
random.seed(0)      # the same random frames and order every run

# %% models
yolo = YOLO("yolo26x.pt")
sam = SAM2VideoPredictor(overrides={"model": "sam2.1_l.pt", "imgsz": 1024, "save": False, "verbose": False, "device": "mps", "vid_stride": 3})  # sam looks at every 3rd frame
sam_image = SAM("sam2.1_l.pt")  # sam on a single frame, for the check frames

# %% helpers
def our_bottles(found):  # yolo's bottles that have the red label in them, not other bottles in the room (like a black thermos)
    hsv = cv2.cvtColor(found.orig_img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 150, 80), (10, 255, 255)) + cv2.inRange(hsv, (170, 150, 80), (180, 255, 255))
    boxes = []
    for x1, y1, x2, y2 in found.boxes.xyxy.tolist():
        inside = red[int(y1):int(y2), int(x1):int(x2)]
        if inside.size > 0 and (inside > 0).mean() >= 0.01:
            boxes.append([x1, y1, x2, y2])
    return boxes

def bottles(frame, conf):  # the boxes of our bottle in one frame
    return our_bottles(yolo(frame, classes=[39], conf=conf, verbose=False, device="mps")[0])  # 39 = bottle

def overlap(a, b):  # how much two boxes overlap, from 0 to 1 (IoU)
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)

def cut(video, start, new_name):  # the video from frame number start on (exact even when the frame rate changes)
    os.system(f'ffmpeg -y -loglevel error -i "{video}" -vf "select=gte(n\\,{start})" -fps_mode passthrough -an -crf 15 -preset veryfast {new_name}')
    return new_name

def find_bottle(video):  # the first frame with a bottle: the video from there, the bottle's box, the frame number
    for start, found in enumerate(yolo(video, stream=True, classes=[39], conf=0.5, verbose=False, device="mps")):
        if our_bottles(found):
            box = our_bottles(found)[0]
            if start > 0:
                video = cut(video, start, "cut.mp4")
            return video, box, start
    return video, None, 0

# %% outline
def outline(result, length):
    mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
    pieces, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bottle = np.concatenate(pieces)

    hsv = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 150, 80), (10, 255, 255)) + cv2.inRange(hsv, (170, 150, 80), (180, 255, 255))
    near = cv2.dilate(mask, None, iterations=int(length / 20))  # the bottle plus a thin band around it
    spots, hierarchy = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for spot in spots:
        touches = near[spot[:, 0, 1], spot[:, 0, 0]].any()  # the cap touches the bottle, reflections do not
        small = cv2.contourArea(spot) <= 0.15 * mask.sum()  # the cap is small, a hand holding the bottle is not
        if touches and small and cv2.contourArea(spot) >= 30:
            bottle = np.concatenate([bottle, spot])
    return cv2.convexHull(bottle)

# %% save_example
def save_example(result, shape, path):
    height, width = result.orig_img.shape[:2]
    cv2.imwrite(path + ".jpg", result.orig_img)
    label = "0"
    for x, y in shape.reshape(-1, 2):
        label = label + f" {x / width} {y / height}"
    open(path + ".txt", "w").write(label)

# %% check frames: random frames from random places in every video, outlined by yolo + sam on that single frame
os.makedirs(DATA + "/val", exist_ok=True)
os.makedirs(DATA + "/train", exist_ok=True)
open(DATA + "/data.yaml", "w").write("path: " + DATA + "\ntrain: train\nval: val\nnames: [bottle]")

videos = sorted(glob.glob(FOLDER + "/videos/*"))
check = {}
for video in videos:
    name = os.path.basename(video).split(".")[0]  # flip3.mp4 -> flip3
    capture = cv2.VideoCapture(video)
    check[name] = random.sample(range(int(capture.get(cv2.CAP_PROP_FRAME_COUNT))), CHECK_FRAMES)
    for frame_number in check[name]:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok:
            continue
        seen = bottles(frame, 0.5)
        if not seen:
            continue
        result = sam_image(frame, bboxes=[seen[0]], verbose=False, device="mps")[0]
        if not result.masks:
            continue
        length = max(seen[0][2] - seen[0][0], seen[0][3] - seen[0][1])
        save_example(result, outline(result, length), f"{DATA}/val/{name}_{frame_number}")
print(len(glob.glob(DATA + "/val/*.jpg")), "check frames ready")

# %% teacher: sam follows the bottle, yolo checks every frame, and sam starts again if it loses the bottle
def teach(video, name):
    piece = video
    offset = 0  # where the current piece starts in the original video
    while True:
        piece, box, start = find_bottle(piece)
        if box is None:
            return
        offset = offset + start
        length = max(box[2] - box[0], box[3] - box[1])
        last = (-1000, -1000)
        agreed = 0    # the last frame where yolo agreed with sam
        wrong = 0     # frames in a row where yolo sees a bottle that sam does not follow
        restart = None
        for frame_number, result in enumerate(sam(source=piece, bboxes=[box], stream=True)):
            original = offset + 3 * frame_number + 2  # this frame's number in the original video
            shape = None
            if result.masks:
                shape = outline(result, length)
            seen = bottles(result.orig_img, 0.25)
            agree = False
            if shape is not None:
                x, y, w, h = cv2.boundingRect(shape)
                agree = any(overlap([x, y, x + w, y + h], b) > 0.5 for b in seen)
            if agree:
                agreed = frame_number
                wrong = 0
            elif seen:
                wrong = wrong + 1
                if wrong == 5:  # half a second: sam lost the bottle, start it again from here
                    restart = original
                    break
            if shape is None or frame_number - agreed > 10:
                continue  # yolo has not agreed for a second, do not trust sam here
            if min(abs(original - c) for c in check[name]) < 30:
                continue  # too close to a check frame, it would be almost the same picture
            middle, radius = cv2.minEnclosingCircle(shape)
            if radius > length:
                continue
            if math.dist(middle, last) < length / 10:
                continue
            last = middle
            save_example(result, shape, f"{DATA}/train/{name}_{original}")
        if restart is None:
            return
        print(name, "- sam lost the bottle at frame", restart, "and starts again")
        piece = cut(video, restart, "part.mp4")
        offset = restart

# %% student
student = YOLO("yolo26l-seg.pt")

def show_accuracy(trainer):  # runs after every epoch, and once more at the end for the best model
    accuracy = round(trainer.metrics.get("metrics/mAP50-95(M)", 0), 3)
    if getattr(trainer, "finished", False):
        print("best model - mask accuracy (mAP50-95):", accuracy)
    else:
        print("epoch", trainer.epoch + 1, "- mask accuracy (mAP50-95):", accuracy)
    trainer.finished = trainer.stop
student.add_callback("on_fit_epoch_end", show_accuracy)

# %% one video at a time: teach on the video, a short training, stop adding videos when they stop helping
random.shuffle(videos)  # mixed order, so the first videos are not all from the same day
best = 0
no_help = 0
for number, video in enumerate(videos, 1):
    start_time = time.time()
    name = os.path.basename(video).split(".")[0]
    teach(video, name)
    print(name, "done,", len(glob.glob(DATA + "/train/*.jpg")), "training frames so far")
    if len(glob.glob(DATA + "/train/*.jpg")) == 0:
        continue

    # a short training on up to 2000 random frames from all the videos so far, so every round takes about the same time
    frames = glob.glob(DATA + "/train/*.jpg")
    open(DATA + "/round.txt", "w").write("\n".join(random.sample(frames, min(2000, len(frames)))))
    open(DATA + "/round.yaml", "w").write("path: " + DATA + "\ntrain: round.txt\nval: val\nnames: [bottle]")
    metrics = student.train(data=DATA + "/round.yaml", epochs=3, degrees=180, flipud=0.5,
                            device="mps", project=FOLDER, name="training", exist_ok=True)
    student.save(FOLDER + "/bottle_seg.pt")
    accuracy = metrics.seg.map
    print(f"after {number} of {len(videos)} videos: mask mAP50-95 = {accuracy:.3f} (mAP50 = {metrics.seg.map50:.3f}), "
          f"this round took {(time.time() - start_time) / 60:.0f} minutes")
    if accuracy >= TARGET:
        print("good enough, no need for more videos")
        break
    if accuracy > best + 0.01:
        best = accuracy
        no_help = 0
    else:
        no_help = no_help + 1
    if no_help == 3:
        print("3 videos in a row did not help, no need for more videos")
        break

del yolo, sam, sam_image

# %% final, long training on all the frames
metrics = student.train(data=DATA + "/data.yaml", epochs=300, time=FINAL_HOURS, patience=30,
                        degrees=180, flipud=0.5, device="mps", project=FOLDER, name="final", exist_ok=True)
student.save(FOLDER + "/bottle_seg.pt")
print(f"final model: mask mAP50-95 = {metrics.seg.map:.3f} (mAP50 = {metrics.seg.map50:.3f})")

# %% run the trained student on a video: segmentation, center of mass, cap, time
student = YOLO(FOLDER + "/bottle_seg.pt")
video = FOLDER + "/new_videos/flip.mp4"
start = time.time()

frame_number = 0
for result in student(video, stream=True, save=True, project=FOLDER, name="results", exist_ok=True, verbose=False, device="mps",
                      retina_masks=True):  # outlines at the video's full resolution
    frame_number = frame_number + 1
    if not result.masks:
        print(frame_number, "no bottle")
        continue

    bottle = np.zeros(result.orig_img.shape[:2], np.uint8)
    cv2.fillPoly(bottle, [result.masks.xy[0].astype(np.int32)], 255)
    m = cv2.moments(bottle)
    if m["m00"] == 0:
        print(frame_number, "no bottle")
        continue
    bottle_x = m["m10"] / m["m00"]
    bottle_y = m["m01"] / m["m00"]

    # the label is red too, so the cap is the red spot on the bottle farthest from its middle
    hsv = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 150, 80), (10, 255, 255)) + cv2.inRange(hsv, (170, 150, 80), (180, 255, 255))
    spots, hierarchy = cv2.findContours(cv2.bitwise_and(red, bottle), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cap = None
    farthest = 0
    for spot in spots:
        s = cv2.moments(spot)
        if s["m00"] < 30:
            continue
        x = s["m10"] / s["m00"]
        y = s["m01"] / s["m00"]
        if math.dist((x, y), (bottle_x, bottle_y)) > farthest:
            farthest = math.dist((x, y), (bottle_x, bottle_y))
            cap = (x, y)
    if cap is None:
        print(frame_number, "bottle:", round(bottle_x), round(bottle_y), "cap: not found")
        continue
    print(frame_number, "bottle:", round(bottle_x), round(bottle_y), "cap:", round(cap[0]), round(cap[1]))

print("it took", round(time.time() - start, 1), "seconds")
