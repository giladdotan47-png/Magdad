from .constants import *
import operator
import numpy as np
import random

"""
each function returns as follows:
the X values are in this order: [vid_idx, frame_idx, x_bottle, y_bottle, x_cap, y_cap]
the labels values are in this order: [vid_idx, label] 
"""

def splitNewData() -> None:
    """
        this file loads a single file of data, and splits it between the training/validation/test datasets
        """
    # loading data
    with open(NEW_DATA_FILENAME, "r") as file:
        newDataLines = file.readlines()

    random.shuffle(newDataLines)

    n = len(newDataLines)

    # calculating how much lines each dataset will get
    trainingLines = int(TRAIN_SIZE * n)
    validationLines = int(VAL_SIZE * n)

    # adding the new training data
    with open(TRAIN_DATA_FILENAME, "r+") as file:
        oldTrainingData = file.readlines()
        oldTrainingData.extend(newDataLines[:trainingLines])
        file.writelines(oldTrainingData)

    # adding the new validation data
    with open(VAL_DATA_FILENAME, "r+") as file:
        oldValData = file.readlines()
        oldValData.extend(newDataLines[trainingLines:trainingLines + validationLines])
        file.writelines(oldValData)

    # adding the new test data
    with open(TEST_DATA_FILENAME, "r+") as file:
        oldTestData = file.readlines()
        oldTestData.extend(newDataLines[trainingLines + validationLines:])
        file.writelines(oldTestData)

def rindex(lst, value):
    return len(lst) - operator.indexOf(reversed(lst), value) - 1

def loadDatasetToArrays(data_path):
    with open(data_path, "r") as file:
        dataLines = file.readlines()

    final_data_arr = np.zeros((1, DATA_INPUT_SIZE + 2)) # + vid_idx + frame_idx
    final_labels_arr = np.zeros((1, LABELS_INPUT_SIZE + 1)) # + vid_idx
    vid_idx = -1
    for data in dataLines:
        vid_idx += 1
        data = data.split(",")

        # removing the name and the seperator "2"
        try:
            data = data[1:rindex(data, "2\n")]
        except:
            data = data[1:rindex(data, "2")]

        # separating the data from the labels
        data, label = data[2:], data[1]

        # creating the array in the right shape
        frame_idx = -1
        for frameNum in range(int(len(data) / DATA_PER_FRAME)):
            frame_idx += 1

            frameArr = np.zeros((1, DATA_INPUT_SIZE))
            frameArr[0][0] = vid_idx
            frameArr[0][1] = frame_idx

            # loading the data for each frame
            frameDataIdx = 2
            if LOAD_CAP_X:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 0])
                frameDataIdx += 1
            if LOAD_CAP_Y:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 1])
                frameDataIdx += 1
            if LOAD_CAP_Z:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 2])
                frameDataIdx += 1
            if LOAD_BOTTLE_X:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 3])
                frameDataIdx += 1
            if LOAD_BOTTLE_Y:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 4])
                frameDataIdx += 1
            if LOAD_BOTTLE_Z:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 5])
                frameDataIdx += 1
            if LOAD_DURATION:
                frameArr[0][frameDataIdx] = float(data[frameNum * DATA_PER_FRAME + 6])

            # adding the frame
            final_data_arr = np.concatenate((final_data_arr, frameArr), axis=0)

        # creating the labels array
        labelArr = np.zeros((1, LABELS_INPUT_SIZE + 1))
        labelArr[0][0] = vid_idx
        for argIdx in range(LABELS_INPUT_SIZE):
            labelArr[0][argIdx] = float(label[argIdx])

        final_labels_arr = np.concatenate((final_labels_arr, labelArr), axis=0)

    return final_data_arr, final_labels_arr


def loadTrain():
    return loadDatasetToArrays(TRAIN_DATA_FILENAME)

def loadVal():
    return loadDatasetToArrays(VAL_DATA_FILENAME)

def loadTest():
    return loadDatasetToArrays(TEST_DATA_FILENAME)