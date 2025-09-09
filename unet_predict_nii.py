import os
from pathlib import Path
import numpy as np
import nibabel as nib
import cv2
import tensorflow as tf
from keras_unet_collection import models
from tqdm import tqdm

# ================= CONFIG =================
INPUT_FOLDER = "C:/Users/George/Desktop/nnUNet_raw/Dataset015_Placentomes_v6/3d_5fold_fullres_predictions"
OUTPUT_FOLDER = "C:/Users/George/Desktop/nnUNet_raw/Dataset015_Placentomes_v6/3d_5fold_fullres_predictions/unet"
WEIGHTS_PATH = "./checkpoint/067attunetvgg19.h5"

IMG_SIZE = (256, 256)   # must match training size
CHANNELS = 3            # if you trained with RGB, else 1

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ================= MODEL =================
print("🔹 Loading UNet model...")
model = models.att_unet_2d(
    filter_num=[32, 64, 128, 256, 512],
    n_labels=1,
    input_size=(256, 256, 3),  # same as during training
    batch_norm=True,
    backbone="VGG19",
    weights="imagenet",               # do not use pretrained ImageNet weights here
    output_activation="Sigmoid"
)
model.load_weights(WEIGHTS_PATH)
print("✅ Weights loaded from:", WEIGHTS_PATH)

# ================= PROCESSING =================
nii_files = list(Path(INPUT_FOLDER).rglob("*.nii.gz"))
print(f"Found {len(nii_files)} volumes for prediction.")

for nii_path in tqdm(nii_files, desc="Predicting Volumes"):
    nii = nib.load(str(nii_path))
    volume = nii.get_fdata()
    affine = nii.affine
    header = nii.header

    H, W, D = volume.shape
    pred_mask = np.zeros((H, W, D), dtype=np.uint8)

    for z in range(D):
        slice_img = volume[:, :, z]

        if np.all(slice_img == 0):
            continue

        # Normalize slice
        resized = cv2.resize(slice_img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        norm_slice = ((resized - resized.min()) / (resized.max() - resized.min()) * 255).astype(np.uint8)

        if CHANNELS == 3:
            input_img = cv2.cvtColor(norm_slice, cv2.COLOR_GRAY2BGR)
        else:
            input_img = np.expand_dims(norm_slice, axis=-1)

        input_img = np.expand_dims(input_img, axis=0).astype("float32")

        # Predict mask
        pred = model.predict(input_img, verbose=0)[0, :, :, 0]
        pred = (pred > 0.05).astype(np.uint8)
        print(np.unique(pred))

        # Resize back to original size
        pred_resized = cv2.resize(pred, (W, H), interpolation=cv2.INTER_NEAREST)
        pred_mask[:, :, z] = pred_resized

    # Save 3D predicted mask
    out_path = Path(OUTPUT_FOLDER) / nii_path.name
    nib.save(nib.Nifti1Image(pred_mask, affine, header), str(out_path))

print("🎉 Prediction complete. Masks saved to:", OUTPUT_FOLDER)
