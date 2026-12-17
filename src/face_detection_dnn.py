
import cv2
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load image
image_path = BASE_DIR / "sample_images" / "multii.jpg"
img = cv2.imread(str(image_path))

if img is None:
    print("Image not found!")
    exit()

# Load DNN model files
prototxt = BASE_DIR / "models" / "deploy.prototxt"
weights = BASE_DIR / "models" / "res10_300x300_ssd_iter_140000.caffemodel"

if not prototxt.exists() or not weights.exists():
    print("Model files missing!")
    exit()

# Load pretrained neural network
net = cv2.dnn.readNetFromCaffe(
    str(prototxt),
    str(weights)
)

print("DNN model loaded successfully!")

# Get image dimensions
h, w = img.shape[:2]

# Convert image into a blob
blob = cv2.dnn.blobFromImage(
    cv2.resize(img, (300, 300)),
    1.0,
    (300, 300),
    (104.0, 177.0, 123.0)
)

# Pass image to neural network
net.setInput(blob)

# Get predictions
detections = net.forward()
print("Detection shape:", detections.shape)

confidences = detections[0, 0, :, 2]

print("Maximum confidence:", confidences.max())
print("Number of predictions:", len(confidences))

total_faces = 0
confidence_threshold = 0.2

# Process detections
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > confidence_threshold:

        # Get bounding box coordinates
        box = detections[0, 0, i, 3:7] * [w, h, w, h]

        x1, y1, x2, y2 = box.astype("int")

        # Keep coordinates inside image boundaries
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        total_faces += 1

        # Draw bounding box
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display confidence
        label = f"Face: {confidence * 100:.1f}%"

        cv2.putText(
            img,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        print(f"Face {total_faces}: {confidence * 100:.2f}%")

print("Total faces detected:", total_faces)

# Display result
cv2.imshow("DNN Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
