import cv2
from ultralytics import YOLO

# --- CONFIGURATION ---
# Make sure 'best.pt' is in the same folder as this script
MODEL_PATH = 'best.pt'

# Change this to your test video file
# To use your webcam or RPi camera, change this to 0
VIDEO_SOURCE = 'tfootage.mp4' 
# ---------------------

print(f"Loading model from {MODEL_PATH}...")
try:
    # Load your custom-trained model
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

print(f"Opening video source: {VIDEO_SOURCE}")
cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print(f"Error: Could not open video source {VIDEO_SOURCE}")
    exit()

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # --- KEY CHANGES HERE ---
        # Run YOLOv8 *tracking* on the frame
        # persist=True tells the tracker to remember IDs between frames
        # classes=1 tells the model to ONLY look for 'person'
        # conf=0.47 tells the model to only show detections it is > 47% sure about
        results = model.track(
            frame, 
            persist=True, 
            verbose=False, 
            classes=1, 
            conf=0.61
        )
        # ------------------------

        # Get the first result (index 0)
        # .plot() will draw the boxes AND the tracking IDs
        annotated_frame = results[0].plot()

        # Display the annotated frame
        cv2.imshow("YOLOv8 Tracking (Humans > 47%)", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quitting...")
            break
    else:
        # Break the loop if the end of the video is reached
        print("Video ended.")
        break

# Release the video capture object and close all windows
cap.release()
cv2.destroyAllWindows()

