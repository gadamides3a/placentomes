import os
import numpy as np
from PIL import Image

# List of directories to process
directories = [
    r"C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo/train/images",
    r"C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo/val/images",
    r"C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo/test/images"
]

for dir_path in directories:
    for filename in os.listdir(dir_path):
        if filename.lower().endswith('.png'):
            img_path = os.path.join(dir_path, filename)

            # Open and convert image to grayscale (if not already)
            img = Image.open(img_path).convert('L')
            img_array = np.array(img)

            # Threshold: set all values > 0 to 1
            img_array[img_array > 0] = 255

            # Save back to the original path
            Image.fromarray(img_array.astype(np.uint8)).save(img_path)

print("Done processing all images.")
