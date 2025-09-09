import os
import shutil
import random
import re

# Paths
base_dir = "C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo"
train_img_dir = os.path.join(base_dir, "train", "images")
train_lbl_dir = os.path.join(base_dir, "train", "labels")
val_img_dir = os.path.join(base_dir, "val", "images")
val_lbl_dir = os.path.join(base_dir, "val", "labels")

# Ensure val dirs exist
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

# Get all image filenames
image_files = [f for f in os.listdir(train_img_dir) if f.endswith(('.png', '.jpg'))]

# Extract unique animal IDs from filenames (prefix before first "_")
animal_ids = list(set([re.split(r'[_-]', f)[0] for f in image_files]))
print(f"Found {len(animal_ids)} unique animals.")

# Choose 5 random animals
selected_animals = random.sample(animal_ids, 5)
print(f"Selected animals for validation: {selected_animals}")

# Move images and labels
for f in image_files:
    animal_id = re.split(r'[_-]', f)[0]
    if animal_id in selected_animals:
        # Move image
        shutil.move(os.path.join(train_img_dir, f), os.path.join(val_img_dir, f))

        # Move corresponding label
        label_file = os.path.splitext(f)[0] + ".txt"
        label_path = os.path.join(train_lbl_dir, label_file)
        if os.path.exists(label_path):
            shutil.move(label_path, os.path.join(val_lbl_dir, label_file))