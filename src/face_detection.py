
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load image
image_path = BASE_DIR / "sample_images" / "test.jpg"
img = cv2.imread(str(image_path))

if img is None:
    print("Image not found!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Improve image contrast
#gray = cv2.equalizeHist(gray)

# Load Haar Cascade
cascade_path = BASE_DIR / "models" / "haarcascade_frontalface_default.xml"

face_detector = cv2.CascadeClassifier(str(cascade_path))

if face_detector.empty():
    print("Face detector failed to load!")
    exit()

# Detect faces
faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=5,
    minSize=(25, 25)
)

print("Total faces detected:", len(faces))

# Draw rectangles
for i, (x, y, w, h) in enumerate(faces):

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    print(f"Face {i+1}: x={x}, y={y}, w={w}, h={h}")

cv2.imshow("Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
