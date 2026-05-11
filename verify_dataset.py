import cv2
import numpy as np
from pathlib import Path
import random

# IMPORTANT: Update this to match the actual folder name in your project
DATASET_PATH = Path("Potholes-and-Roads-Instance-Segmentation-5")

img_dir = DATASET_PATH / "train" / "images"
lbl_dir = DATASET_PATH / "train" / "labels"

images = list(img_dir.glob("*.jpg"))
print(f"Found {len(images)} training images")

if len(images) == 0:
    print("⚠️  No images found! Check DATASET_PATH.")
    exit()

# Pick 5 random samples
samples = random.sample(images, min(5, len(images)))

# Different colors for each class
colors = {
    0: (0, 255, 0),      # pothole = green
    1: (255, 100, 0),    # road = blue
}
class_names = {0: "pothole", 1: "road"}

for img_path in samples:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    overlay = img.copy()

    label_path = lbl_dir / (img_path.stem + ".txt")
    if not label_path.exists():
        print(f"⚠️  No label for {img_path.name}")
        continue

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            cls = int(parts[0])
            coords = list(map(float, parts[1:]))

            points = np.array([
                [coords[i] * w, coords[i+1] * h]
                for i in range(0, len(coords), 2)
            ], dtype=np.int32)

            color = colors.get(cls, (255, 255, 255))
            cv2.fillPoly(overlay, [points], color)
            cv2.polylines(img, [points], True, color, 2)

            # Draw class label at the first point
            cv2.putText(img, class_names.get(cls, str(cls)),
                        tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

    blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)

    cv2.imshow(f"{img_path.name} - press any key for next", blended)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\n✅ Verification done!")