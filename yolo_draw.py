import os
import cv2

# Paths
img_dir = r'C:\Users\George\Desktop\nnUNet_raw\Dataset016_Placentomes_2classes\yolo\train\images'
label_dir = r'C:\Users\George\Desktop\nnUNet_raw\Dataset016_Placentomes_2classes\yolo\train\labels'
save_dir = r'C:\Users\George\Desktop\nnUNet_raw\Dataset016_Placentomes_2classes\yolo\train\draw'

# Create save directory if not exists
os.makedirs(save_dir, exist_ok=True)

# Class colors: class_id -> BGR
class_colors = {
    0: (0, 255, 0),   # Green for class 0
    1: (0, 0, 255),   # Red for class 1
}

# Process each image
for filename in os.listdir(img_dir):
    if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue

    img_path = os.path.join(img_dir, filename)
    label_path = os.path.join(label_dir, os.path.splitext(filename)[0] + '.txt')

    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Skipping {filename}, cannot read.")
        continue

    h, w = img.shape[:2]

    # Draw bounding boxes if label exists
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue  # Skip malformed lines

                class_id, x_center, y_center, bw, bh = map(float, parts)
                class_id = int(class_id)

                # Convert from YOLO format to pixel coords
                x1 = int((x_center - bw / 2) * w)
                y1 = int((y_center - bh / 2) * h)
                x2 = int((x_center + bw / 2) * w)
                y2 = int((y_center + bh / 2) * h)

                color = class_colors.get(class_id, (255, 255, 255))  # white for unknown class
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Save the image with drawn boxes
    save_path = os.path.join(save_dir, filename)
    cv2.imwrite(save_path, img)

print("✅ All images processed and saved to:", save_dir)
