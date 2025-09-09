import os
from pathlib import Path
import numpy as np
import nibabel as nib
import cv2
from ultralytics import YOLO
from tqdm import tqdm
from scipy.ndimage import label
from vedo import Volume, show

# === CONFIGURATION ===
INPUT_FOLDER = "C:/Users/George/Desktop/nnUNet_raw/Dataset015_Placentomes_v6/3d_5fold_fullres_predictions"
MODEL_PATH = "runs/detect/train/weights/best.pt"
OUTPUT_FOLDER = "C:/Users/George/Desktop/nnUNet_raw/Dataset015_Placentomes_v6/3d_5fold_fullres_predictions/yolo"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
model = YOLO(MODEL_PATH)
nii_files = list(Path(INPUT_FOLDER).rglob("*.nii.gz"))

for nii_path in tqdm(nii_files, desc="Processing Volumes"):
    nii = nib.load(str(nii_path))
    volume = nii.get_fdata()
    affine = nii.affine
    header = nii.header

    # These store the class votes per voxel
    mask_votes = {
        1: np.zeros(volume.shape, dtype=np.uint16),
        2: np.zeros(volume.shape, dtype=np.uint16),
    }

    for z in range(volume.shape[2]):
        slice_img = volume[:, :, z]
        if np.all(slice_img == 0):
            continue

        norm_slice = ((slice_img - slice_img.min()) / (slice_img.ptp() + 1e-5) * 255).astype(np.uint8)
        bgr_slice = cv2.cvtColor(norm_slice, cv2.COLOR_GRAY2BGR)
        results = model(bgr_slice, verbose=False)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                label_val = cls_id + 1  # 1 or 2

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(slice_img.shape[1], x2), min(slice_img.shape[0], y2)
                roi = slice_img[y1:y2, x1:x2]
                non_zero = roi > 0

                mask_votes[label_val][y1:y2, x1:x2, z][non_zero] += 1  # accumulate vote

    # Now create an initial combined mask by picking max vote per voxel
    vote_map = np.stack([mask_votes[1], mask_votes[2]], axis=0)  # shape: [2, H, W, D]
    combined_mask = np.argmax(vote_map, axis=0) + 1  # returns 1 or 2 (class), 0 if all 0

    # Zero out where both are 0
    combined_mask[(mask_votes[1] == 0) & (mask_votes[2] == 0)] = 0

    # Connected component labeling
    structure = np.ones((3, 3, 3), dtype=np.int8)
    labeled_volume, num_features = label(combined_mask > 0, structure=structure)

    final_mask = np.zeros_like(combined_mask)

    for i in range(1, num_features + 1):
        region = labeled_volume == i

        votes_1 = np.sum(mask_votes[1][region])
        votes_2 = np.sum(mask_votes[2][region])

        majority = 1 if votes_1 >= votes_2 else 2
        final_mask[region] = majority

    # Save final result
    out_path = Path(OUTPUT_FOLDER) / nii_path.name
    nib.save(nib.Nifti1Image(final_mask, affine, header), str(out_path))

    vol = Volume(final_mask)
    show(vol, axes=1, viewup="z", title="3D Segmentation")

print("✅ Saved refined masks to:", OUTPUT_FOLDER)