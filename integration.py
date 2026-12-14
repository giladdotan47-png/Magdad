# imports
import time
import cv2
import serial
from detection import find_bottle
from prediction import predict_height


#settings
CAMERA_NUMBER = 1
PORT = '/dev/cu.usbmodemE8F60AC05CE82'
BAUD_RATE = 115200
SEND_TO_ARDUINO = True

# the model was trained on 120 frames a second
MODEL_FRAMES_A_SECOND = 120

# rows in an image of 1080 rows, that were measured with the camera in its place
ZERO_ROW = 619
TOP_ROW = 523
BOTTOM_ROW = 715
CM_FROM_TOP_ROW_TO_BOTTOM_ROW = 22

# the prediction is the center of the bottle, the motor needs its bottom
HALF_BOTTLE_MM = 102.5


# camera
camera = cv2.VideoCapture(CAMERA_NUMBER)

# camera wakeup
for i in range(30):
    ok, frame = camera.read()
    if ok and frame is not None:
        break
    time.sleep(0.1)

print("size of the image:", frame.shape[1], "x", frame.shape[0])


# arduino
if SEND_TO_ARDUINO:
    arduino = serial.Serial(port=PORT, baudrate=BAUD_RATE, timeout=1)
    time.sleep(2)
    arduino.reset_input_buffer()

# function to send a number to the arduino
def send_command(number):
    message = "a" + str(number) + "\n"
    arduino.write(message.encode('utf-8'))
    if arduino.in_waiting > 0:
        response = arduino.read(arduino.in_waiting).decode('utf-8', errors='ignore').strip()
        print("Arduino replied:", response)


# function to change a row of the image (of 1080 rows) to millimeters for the motor
def row_to_millimeters(row):
    rows_above_zero = ZERO_ROW - row
    millimeters = rows_above_zero * CM_FROM_TOP_ROW_TO_BOTTOM_ROW * 10 / (BOTTOM_ROW-TOP_ROW)
    return millimeters - HALF_BOTTLE_MM


# function to find the bottle in between two bottles. part 0 is the first bottle and part 1 is the second
def bottle_in_between(first_bottle, second_bottle, part):
    first_center = first_bottle["bottle_center"]
    second_center = second_bottle["bottle_center"]
    center_x = first_center[0] + part * (second_center[0] - first_center[0])
    center_y = first_center[1] + part * (second_center[1] - first_center[1])

    first_cap = first_bottle["cap_center"]
    second_cap = second_bottle["cap_center"]
    cap_x = first_cap[0] + part*(second_cap[0] - first_cap[0])
    cap_y = first_cap[1] + part * (second_cap[1] - first_cap[1])

    return {"found": True, "sure": True, "bottle_center": (center_x, center_y), "cap_center": (cap_x, cap_y)}



# video of the run
video_file = "recordings/integration_" + time.strftime("%Y-%m-%d_%H-%M-%S") + ".mp4"
video_type = cv2.VideoWriter_fourcc("m", "p", "4", "v")
video_size = (frame.shape[1], frame.shape[0])
video = cv2.VideoWriter(video_file, video_type, 16, video_size)


# main loop
# s to start e to end
green = (0, 255, 0)
blue = (255, 0, 0)
yellow = (0,255,255)

recording = False
all_frames = 0
frame_number = 0
start_time = 0
last_bottle = None
last_time = None
sent_millimeters = None
sent_row = None

print("s start e end")

while True:
    # read a picture
    ok, frame = camera.read()
    if not ok:
        print("the camera stopped")
        break
    now = time.time()

    # keys
    all_frames = all_frames + 1
    if all_frames % 10 == 0:
        small = cv2.resize(frame, (160, 90))
        cv2.imshow("s  start e  end", small)
    key = cv2.waitKey(1)
    if key == ord("s"):
        recording = True
        start_time = now
        print("started")
    if key == ord("e"):
        print("ended")
        break

    if not recording:
        continue

    # find the bottle
    bottle = find_bottle(frame)
    bottle_is_clear = bottle["found"] and bottle["sure"]
    last_is_clear = last_bottle is not None and last_bottle["found"] and last_bottle["sure"]

    # bottles in between
    # the loop is slower than 120 frames a second, so the model also gets the bottles that it missed since the last picture
    in_between = 0
    if last_time is not None:
        in_between = round((now - last_time) * MODEL_FRAMES_A_SECOND) - 1

    for i in range(in_between):
        if bottle_is_clear and last_is_clear:
              part = (i + 1) / (in_between + 1)
              predict_height(bottle_in_between(last_bottle, bottle, part), frame)
        else:
            predict_height(bottle, frame)

    last_bottle = bottle
    last_time = now

    # predict
    height = predict_height(bottle, frame)

    #send to the arduino
    if bottle["found"] and height is not None:
        row = height * 1080 / frame.shape[0]
        sent_millimeters = int(row_to_millimeters(row))
        sent_row = int(height)
        if SEND_TO_ARDUINO:
            send_command(sent_millimeters)

    # draw and save
    frame_number = frame_number + 1
    if bottle["found"]:
        cv2.line(frame, bottle["bottle_center"], bottle["cap_center"], green, 4)
        cv2.circle(frame, bottle["bottle_center"], 10, blue, -1)
        cv2.circle(frame, bottle["cap_center"], 10, yellow, -1)
    if sent_row is not None:
        cv2.line(frame, (0, sent_row), (frame.shape[1], sent_row), green, 4)
    cv2.putText(frame, "frame: " + str(frame_number), (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, green, 3)
    cv2.putText(frame, "sent to the arduino: " + str(sent_millimeters), (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, green, 3)
    video.write(frame)


# closing
seconds = time.time() - start_time
print("frames:", frame_number)
print("frames a second:", round(frame_number / seconds, 1))

camera.release()
video.release()
cv2.destroyAllWindows()
if SEND_TO_ARDUINO:
    arduino.close()

print("saved", video_file)
