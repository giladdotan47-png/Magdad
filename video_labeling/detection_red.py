import math
import cv2
import numpy as np

def find_red(image):
    blue, green, red = cv2.split(image)
    how_red = cv2.subtract(red,green)
    return cv2.subtract(how_red, 50)


def find_reddest_place(how_red, size):
    average = cv2.blur(how_red, (size,size))
    low, high, low_place, high_place = cv2.minMaxLoc(average)
    return high_place, high

def is_cap_full(how_red,cap):
    square = cv2.getRectSubPix(how_red, (23,23), cap)
    red_points = np.count_nonzero(square>20)

    return 7<= red_points <=50



def find_bottle(image):
    small_image = cv2.resize(image, (640,360))
    how_red = find_red(small_image)
    label, label_red = find_reddest_place(how_red, 13)

    cv2.circle(how_red, label, 26, 0, -1)
    cap, cap_red = find_reddest_place(how_red,5)


    if cap_red<28 or not is_cap_full(how_red, cap) or math.dist(label,cap)>40:
        return {"found": False, "bottle_center": None, "cap_center": None, "sure": False}

    x = 0.72*label[0] + 0.28*cap[0]
    y = 0.72 * label[1] + 0.28 * cap[1]
    bottle_center = (round(x*2), round(y * 2))
    cap_center = (cap[0]*2,cap[1]*2)

    return {"found":True, "bottle_center": bottle_center, "cap_center": cap_center, "sure": True}


def is_cap_visible(image):
    bottle = find_bottle(image)
    return bottle["found"]
