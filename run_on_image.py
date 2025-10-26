import cv2
from ultralytics import YOLO
import os

# --- CONFIGURATION ---
# Make sure 'best.pt' is in the same folder as this script
MODEL_PATH = 'best.pt'

# Change this to the exact name of the image file you want to process
IMAGE_PATH = 'testi.png' # Or .jpg, .jpeg, etc.

# Set this to True to save the output image, False to just display it
SAVE_OUTPUT = True
# ---------------------

print(f"Loading model from {MODEL_PATH}...")
try:
    # Load your custom-trained model
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

print(f"Loading image: {IMAGE_PATH}")
if not os.path.exists(IMAGE_PATH):
    print(f"Error: Image file not found at {IMAGE_PATH}")
    exit()

# Read the image file
frame = cv2.imread(IMAGE_PATH)

if frame is None:
    print(f"Error: Could not read image file {IMAGE_PATH}")
    exit()

print("Running inference...")
# Run YOLOv8 inference on the image
# Only look for class 1 (person)
results = model(frame, verbose=False, classes=1) 

# Get the first (and only) result
result = results[0]

# Visualize the results on the frame
# This draws the bounding boxes and labels
annotated_frame = result.plot()

print("Inference complete.")

# Display the annotated frame in a window
window_name = "YOLOv8 Inference Result"
cv2.imshow(window_name, annotated_frame)

# Save the output image if requested
if SAVE_OUTPUT:
    output_filename = os.path.splitext(IMAGE_PATH)[0] + "_output.png"
    cv2.imwrite(output_filename, annotated_frame)
    print(f"Output image saved as: {output_filename}")

# Wait indefinitely until a key is pressed, then close the window
print("Press any key to close the image window...")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Done.")

