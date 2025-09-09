import os
import numpy as np
import nibabel as nib
import cv2
from collections import defaultdict

# ================= CONFIG =================
PRED_PNG_FOLDER = r"C:\Users\George\PycharmProjects\Placentomes\attunet_results"
OUTPUT_LABELS_TS = r"C:\Users\George\Desktop\nnUNet_raw\Dataset015_Placentomes_v6\labelsTs"
OUTPUT_3D_PRED = r"C:\Users\George\Desktop\nnUNet_raw\Dataset015_Placentomes_v6\3d_5fold_fullres_predictions\attunet"

# read all PNG files
png_files = [f for f in os.listdir(PRED_PNG_FOLDER) if f.endswith(".png")]

# group slices by case
cases = defaultdict(list)
for f in png_files:
    # assuming format like 4_1_slice18_pred.png
    base = "_".join(f.split("_")[:2])  # '4_1'
    slice_idx = int(f.split("slice")[1].split("_")[0])
    cases[base].append((slice_idx, f))

for case, slices in cases.items():
    # sort slices by slice index
    slices = sorted(slices, key=lambda x: x[0])
    vol_slices = []
    for idx, fname in slices:
        img_path = os.path.join(PRED_PNG_FOLDER, fname)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img.ndim == 3:  # if RGB, convert to grayscale
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        vol_slices.append(img)

    # stack into 3D array
    volume = np.stack(vol_slices, axis=2).astype(np.uint8)

    # create NIfTI image (identity affine)
    affine = np.eye(4)
    nii = nib.Nifti1Image(volume, affine)

    # save to labelsTs
    out_path_labels = os.path.join(OUTPUT_LABELS_TS, f"{case}.nii.gz")
    nib.save(nii, out_path_labels)

    # save to 3d_5fold_fullres_predictions/unet
    out_path_pred = os.path.join(OUTPUT_3D_PRED, f"{case}.nii.gz")
    nib.save(nii, out_path_pred)

    print(f"Saved case {case} to {out_path_labels} and {out_path_pred}")
