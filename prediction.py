# imports
import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
import numpy as np

# settings
FRAMES_THE_MODEL_SEES = 31

#model
this_file = os.path.abspath(__file__)
folder = os.path.dirname(this_file)

model = keras.models.load_model(folder + "/models/prediction_model.keras")

# memory between frames
frames = []
stage = "waiting"
landed_height = None


# function to predict the row of the image where the bottle will stand
def predict_height(bottle, image):
    global stage, landed_height
    image_height = image.shape[0]
    image_width = image.shape[1]

    # the frame
    bottle_is_clear = bottle["found"] and bottle["sure"]
    if bottle_is_clear:
        frame = {}
        frame["cap_x"] = bottle["cap_center"][0] / image_width
        frame["cap_y"] = bottle["cap_center"][1] / image_height
        frame["center_x"] = bottle["bottle_center"][0]/image_width
        frame["center_y"] = bottle["bottle_center"][1] / image_height
    elif len(frames) > 0:
        frame = frames[-1]
    else:
        return None

    # remember the last 31 frames
    if len(frames)==0:
        for i in range(FRAMES_THE_MODEL_SEES):
            frames.append(frame)
    else:
        frames.append(frame)
        frames.pop(0)

    # stage of the flip
    if bottle_is_clear:
        position = find_position(bottle)
        if stage == "landed":
            if position == "tilted" or position == "upside down":
                stage = "waiting"
        elif position == "upside down":
            stage = "in the air"
        elif stage == "in the air" and position == "upright":
             stage = "landed"
             landed_height = frame["center_y"]


    # the bottle landed
    if stage == "landed":
        return round(landed_height * image_height)

    # predict
    numbers = make_numbers(frames)
    answer = model(np.array([numbers]))
    change = float(answer[0][0])
    height = frame["center_y"] + change

    return round(height*image_height)


# function to find if the bottle is upside down, upright or tilted
def find_position(bottle):
    to_the_side = abs(bottle["cap_center"][0] - bottle["bottle_center"][0])
    above = bottle["bottle_center"][1] - bottle["cap_center"][1]

    if above < 0:
        return "upside down"
    if to_the_side < 0.05 * above:
        return "upright"
    if to_the_side > above :
        return "tilted"
    return "in between"

# function to make the 126 numbers that the model gets
def make_numbers(frames):
    center_x = frames[-1]["center_x"]
    center_y = frames[-1]["center_y"]

    numbers = [center_x, center_y]
    for frame in frames:
        numbers.append(frame["cap_x"] - center_x)
        numbers.append(frame["cap_y"] - center_y)
        numbers.append(frame["center_x"]-center_x)
        numbers.append(frame["center_y"] - center_y)
    return numbers
