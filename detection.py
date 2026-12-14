#imports
import math
import os, sys
import cv2
from ultralytics import YOLO

# model
this_file = os.path.abspath(__file__)
folder = os.path.dirname(this_file)
running_on_mac = sys.platform=="darwin"

if running_on_mac:
    model = YOLO(folder + "/models/detection_mac.mlpackage", task="segment")
else:
    model = YOLO(folder+"/models/detection_windows.pt")



# function to find the bottle in an image
def find_bottle(image):
    no_bottle = {"found": False, "bottle_center": None, "cap_center": None, "sure": False}

    # mask of the bottle (same size as the image)
    results = model(image, retina_masks=True, verbose=False)
    result = results[0]
    if len(result.boxes) == 0:
        return no_bottle
    mask = result.masks.data[0].cpu().numpy()

    # points of the bottle
    bottle_points = find_bottle_points(mask)
    if len(bottle_points) < 2 :
        return no_bottle

    # center and two ends
    bottle_center = find_center(bottle_points)
    narrow_end = find_farthest_point(bottle_points, bottle_center)
    wide_end = find_farthest_point(bottle_points,narrow_end)

    # red points of the cap
    red_points = []
    for point in bottle_points:
        x = point[0]
        y = point[1]
        if is_red(image[y][x]):
            red_points.append(point)

    red_at_narrow_end = find_points_at_end(red_points, narrow_end, wide_end)
    red_at_wide_end = find_points_at_end(red_points, wide_end, narrow_end)

    #cap
    enough_red_at_narrow_end = len(red_at_narrow_end) >= 3
    enough_red_at_wide_end = len(red_at_wide_end)>=3
    more_red_at_narrow_end = len(red_at_narrow_end) > len(red_at_wide_end)
    cap_is_at_narrow_end = enough_red_at_narrow_end and more_red_at_narrow_end

    if cap_is_at_narrow_end:
        cap_center = find_center(red_at_narrow_end)
    elif enough_red_at_wide_end:
        cap_center = find_center(red_at_wide_end)
    else:
        points_at_narrow_end = find_points_at_end(bottle_points, narrow_end, wide_end)
        cap_center = find_center(points_at_narrow_end)

    # sure
    sure = cap_is_at_narrow_end and not touches_edge(mask)

    return {"found": True, "bottle_center": bottle_center, "cap_center": cap_center, "sure": sure}


# function to find some of the points of the bottle (about 50 x 50)
def find_bottle_points(mask):
    left, top, width, height = cv2.boundingRect(mask)
    right = left + width
    bottom = top + height
    step = max(width, height) // 50 + 1

    bottle_points = []
    for y in range(top, bottom, step):
        for x in range(left, right, step):
             if mask[y][x] > 0:
                 bottle_points.append((x, y))
    return bottle_points


# function to check if a pixel is red
def is_red(pixel):
    blue = int(pixel[0])
    green = int(pixel[1])
    red  = int(pixel[2])
    return red >= 80 and green < 0.6 * red and blue < 0.6*red

# function to check if the bottle touches the edge of the image
def touches_edge(mask):
    left, top, width, height = cv2.boundingRect(mask)
    right = left + width
    bottom = top + height
    return left == 0 or top == 0 or right == mask.shape[1] or bottom == mask.shape[0]


# function to find the middle of a list of points
def find_center(points):
    sum_x = 0
    sum_y = 0
    for point in points:
      sum_x = sum_x + point[0]
      sum_y = sum_y + point[1]

    center_x = round(sum_x / len(points))
    center_y = round(sum_y/len(points))
    return (center_x, center_y)


# function to find the point that is farthest from a point
def find_farthest_point(points, from_point):
    farthest_point = points[0]
    farthest_distance = 0
    for point in points:
        distance = math.dist(point, from_point)
        if distance > farthest_distance:
            farthest_point = point
            farthest_distance = distance
    return farthest_point



# function to find the points that are close to one end of the bottle
def find_points_at_end(points, end, other_end):
    bottle_length = math.dist(end, other_end)

    points_at_end = []
    for point in points:
        distance_from_other_end = math.dist(point, other_end)
        if distance_from_other_end > 0.85*bottle_length:
            points_at_end.append(point)
    return points_at_end
