import os
from pathlib import Path
from ultralytics import YOLO
import cv2

# === CONFIGURATION ===
TEST_FOLDER = "C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo/test/images"
MODEL_PATH = "./runs/detect/train5/weights/best.pt"  # adjust as needed
OUTPUT_FOLDER = "./runs/detect/train5/predictions"

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the model
model = YOLO(MODEL_PATH)

# Get all image paths in the test folder
image_paths = list(Path(TEST_FOLDER).rglob("*.jpg")) + list(Path(TEST_FOLDER).rglob("*.png"))

CLASS_COLORS = {
    0: (0, 255, 0),    # Green for class 0
    1: (0, 0, 255),    # Red for class 1
}

# Run inference and draw boxes
for image_path in image_paths:
    results = model(image_path)  # inference

    for result in results:
        img = cv2.imread(str(image_path))
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{'AB' if cls_id == 0 else 'CD'} {conf:.2f}"

            # Draw box and label
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color=color, thickness=2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

        # Save the image with boxes
        output_path = Path(OUTPUT_FOLDER) / image_path.name
        cv2.imwrite(str(output_path), img)

print("✅ Inference complete. Bounding box images saved to:", OUTPUT_FOLDER)
