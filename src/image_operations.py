
import cv2
import numpy as np
from pathlib import Path

# Read image
image_path = Path(__file__).resolve().parent.parent / "sample_images" / "test.jpg"
img = cv2.imread(str(image_path))

if img is None:
    print("Image not found!")
    exit()

# 1. Image dimensions
print("Original shape:", img.shape)

# 2. Access pixel values
print("First pixel:", img[0, 0])

# 3. Resize image
resized = cv2.resize(img, (224, 224))
print("Resized shape:", resized.shape)

# 4. Crop image (center region)
h, w = img.shape[:2]

cropped = img[h//4:3*h//4, w//4:3*w//4]
print("Cropped shape:", cropped.shape)

# 5. Normalize image
normalized = img.astype(np.float32) / 255.0
print("Normalized pixel:", normalized[0, 0])

# Display images
cv2.imshow("Original", img)
cv2.imshow("Resized", resized)
cv2.imshow("Cropped", cropped)

cv2.waitKey(0)
cv2.destroyAllWindows()
