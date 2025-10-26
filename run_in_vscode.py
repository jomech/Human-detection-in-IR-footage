import cv2
from ultralytics import YOLO

# --- CONFIGURATION ---
# Make sure 'best.pt' is in the same folder as this script
MODEL_PATH = 'best.pt'

# Change this to your test video file
# To use your webcam or RPi camera, change this to 0
VIDEO_SOURCE = 'my_test_video.mp4' 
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
        # --- THIS IS THE CHANGE ---
        # Run YOLOv8 inference, but ONLY look for class 1 (person)
        results = model(frame, stream=True, verbose=False, classes=1) 
        # ------------------------

        # Get the first result (since we're processing one frame)
        try:
            result = next(iter(results))
            
            # Visualize the results on the frame
            # This draws the bounding boxes and labels
            annotated_frame = result.plot()

            # Display the annotated frame
            cv2.imshow("YOLOv8 Inference", annotated_frame)
        except StopIteration:
            # Handle cases where the model returns no results for a frame
            cv2.imshow("YOLOv8 Inference", frame)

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

