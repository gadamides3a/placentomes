import os
import nibabel as nib
import numpy as np
import cv2
from skimage.measure import label, regionprops
from tqdm import tqdm

base_path = 'C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/'

# Directories
input_dirs = {
    "train": (base_path +"labelsTr",  base_path + "labelsTr"),
    "test": (base_path + "labelsTs", base_path + "labelsTs"),
}
output_base_dir = base_path + "yolo"

# Create output dirs
for split in ["train", "test"]:
    os.makedirs(os.path.join(output_base_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(output_base_dir, "labels", split), exist_ok=True)

def normalize_bbox(box, image_shape):
    """Convert pixel coordinates to YOLO format."""
    y_min, x_min, y_max, x_max = box
    img_h, img_w = image_shape
    x_center = ((x_min + x_max) / 2) / img_w
    y_center = ((y_min + y_max) / 2) / img_h
    width = (x_max - x_min) / img_w
    height = (y_max - y_min) / img_h
    return x_center, y_center, width, height

def process_case(image_path, label_path, output_images_dir, output_labels_dir):
    """Process a single 3D volume and extract 2D slices with bounding boxes."""
    img_nii = nib.load(image_path)
    lbl_nii = nib.load(label_path)

    img = img_nii.get_fdata()
    lbl = lbl_nii.get_fdata()

    # Normalize image to 0-255
    img = (img - img.min()) / (img.max() - img.min() + 1e-5) * 255
    img = img.astype(np.uint8)

    base_name = os.path.basename(image_path).replace(".nii.gz", "")

    for slice_idx in range(img.shape[2]):
        img_slice = img[:, :, slice_idx]
        lbl_slice = lbl[:, :, slice_idx]

        label_file_content = []

        for class_id in [1, 2]:  # lesion classes
            binary_mask = (lbl_slice == class_id).astype(np.uint8)
            labeled = label(binary_mask)
            props = regionprops(labeled)

            for prop in props:
                y_min, x_min, y_max, x_max = prop.bbox
                x_center, y_center, width, height = normalize_bbox(
                    (y_min, x_min, y_max, x_max), img_slice.shape
                )
                label_file_content.append(f"{class_id - 1} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")


        img_filename = f"{base_name}_slice{slice_idx:03d}.png"
        label_filename = img_filename.replace(".png", ".txt")

        img_rgb = cv2.cvtColor(img_slice, cv2.COLOR_GRAY2RGB)
        cv2.imwrite(os.path.join(output_images_dir, img_filename), img_rgb)
        with open(os.path.join(output_labels_dir, label_filename), "w") as f:
            f.write("\n".join(label_file_content))

# Process all images
for split, (img_dir, lbl_dir) in input_dirs.items():
    print(f"\nProcessing {split} set...")
    image_filenames = sorted(f for f in os.listdir(img_dir) if f.endswith(".nii.gz"))

    for fname in tqdm(image_filenames):
        image_path = os.path.join(img_dir, fname)
        label_path = os.path.join(lbl_dir, fname.replace("images", "labels"))
        output_images_dir = os.path.join(output_base_dir, "images", split)
        output_labels_dir = os.path.join(output_base_dir, "labels", split)

        process_case(image_path, label_path.replace('_0000', ''), output_images_dir, output_labels_dir)