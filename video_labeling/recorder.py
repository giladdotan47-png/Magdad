import cv2
import time

# Open the default camera
cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)

# Get the default frame width and height
#frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
#frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_width = 1280
frame_height = 720
fps = 120

cam.set(cv2.CAP_PROP_FPS, 120)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, fps, (frame_width, frame_height))

# used to record the time when we processed last frame
prev_frame_time = 0

# used to record the time at which we processed current frame
new_frame_time = 0

while True:
    ret, frame = cam.read()

    # Write the frame to the output file
    out.write(frame)

    new_frame_time = time.time()

    # Calculating the fps

    # fps will be number of frame processed in given time frame
    # since their will be most of time error of 0.001 second
    # we will be subtracting it to get more accurate result
    fps = 1/(new_frame_time-prev_frame_time)
    prev_frame_time = new_frame_time

    ## Display the captured frame
    #cv2.imshow('Camera', frame)

    ## Press 'q' to exit the loop
    #if cv2.waitKey(1) == ord('q'):
    #    break

# Release the capture and writer objects
cam.release()
out.release()
cv2.destroyAllWindows()