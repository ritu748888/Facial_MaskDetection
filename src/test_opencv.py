
import cv2
from pathlib import Path

# Get image path
image_path = Path(__file__).resolve().parent.parent / "sample_images" / "test.jpg"

# Read image
img = cv2.imread(str(image_path))

# Check whether image loaded
if img is None:
    print("Image not found!")
    exit()

# Display image dimensions
height, width, channels = img.shape

print("Image loaded successfully!")
print("Height:", height)
print("Width:", width)
print("Channels:", channels)

# Convert image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Display both images
cv2.imshow("Original Image", img)
cv2.imshow("Grayscale Image", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()
