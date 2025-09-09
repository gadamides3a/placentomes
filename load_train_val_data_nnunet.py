from __future__ import print_function

import os
import random
import cv2
import numpy as np
import nibabel as nib

# ================= CONFIG =================
DATASET_PATH = "C:/Users/George/Desktop/nnUNet_raw/Dataset015_Placentomes_v6/"
IMG_SIZE = 256
TIME = 0
limit = 2500
VAL_SPLIT = 0.15   # 15% of animals
G3C = True
RANDOM_SEED = 42   # for reproducibility

def GrayscaleTo3Channels(img):
    grayscale_array = np.array(img)
    color_array = np.empty((*grayscale_array.shape, 3), dtype=np.uint8)
    color_array[:, :, 0] = grayscale_array
    color_array[:, :, 1] = grayscale_array
    color_array[:, :, 2] = grayscale_array
    return color_array

def _process_image_and_mask(img, img_mask=None, only_a=False, only_b=False, only_c=False, only_d=False):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    if img_mask is not None:
        img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    # Clip image intensities
    img = np.clip(img, 0, limit).astype(np.float32)

    # Scale image to 0-255
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min) * 255.0
    else:
        img = np.zeros_like(img, dtype=np.float32)

    if img_mask is not None:
        mask = np.zeros_like(img_mask, dtype=int)
        if only_a: mask |= (img_mask == 1.).astype(int)
        if only_b: mask |= (img_mask == 2.).astype(int)
        if only_c: mask |= (img_mask == 3.).astype(int)
        if only_d: mask |= (img_mask == 4.).astype(int)
        img_mask = mask.astype(np.uint8)

    if G3C:
        img = GrayscaleTo3Channels(img)

    return img, img_mask


def load_train_val_data(only_a=False, only_b=False, only_c=False, only_d=False, leaveEmpty=False):
    imagesTr_path = os.path.join(DATASET_PATH, "imagesTr")
    labelsTr_path = os.path.join(DATASET_PATH, "labelsTr")

    # get base case IDs (animal IDs)
    image_files = sorted([f for f in os.listdir(imagesTr_path) if f.endswith("_0000.nii.gz")])
    base_cases = [f.replace("_0000.nii.gz", ".nii.gz") for f in image_files]

    # split at case level
    random.seed(RANDOM_SEED)
    random.shuffle(base_cases)
    val_size = max(1, int(len(base_cases) * VAL_SPLIT))
    val_cases = set(base_cases[:val_size])
    train_cases = set(base_cases[val_size:])

    def load_cases(cases):
        imgs, masks = [], []
        for case in cases:
            img_path = os.path.join(imagesTr_path, case.replace(".nii.gz", "_0000.nii.gz"))
            mask_path = os.path.join(labelsTr_path, case)

            origImg = nib.load(img_path).get_fdata()
            origMask = nib.load(mask_path).get_fdata()

            for i in range(origImg.shape[2]):
                img = origImg[:, :, i]
                img_mask = origMask[:, :, i]
                img, img_mask = _process_image_and_mask(img, img_mask, only_a, only_b, only_c, only_d)

                # ✅ Skip empty masks
                if leaveEmpty and img_mask.sum() == 0:
                    continue

                imgs.append(img)
                masks.append(img_mask)
        return np.array(imgs), np.array(masks)

    print(f"Loading training data from {len(train_cases)} instances...")
    X_train, Y_train = load_cases(train_cases)
    print(f"Loading validation data from {len(val_cases)} instances...")
    X_val, Y_val = load_cases(val_cases)

    return X_train, Y_train, X_val, Y_val


def load_test_data(only_a=False, only_b=False, only_c=False, only_d=False, leaveEmpty=False):
    imagesTs_path = os.path.join(DATASET_PATH, "imagesTs")
    labelsTs_path = os.path.join(DATASET_PATH, "labelsTs")

    test_files = sorted([f for f in os.listdir(imagesTs_path) if f.endswith("_0000.nii.gz")])
    base_cases = [f.replace("_0000.nii.gz", ".nii.gz") for f in test_files]

    imgs, masks, ids = [], [], []
    for case in base_cases:
        img_path = os.path.join(imagesTs_path, case.replace(".nii.gz", "_0000.nii.gz"))
        mask_path = os.path.join(labelsTs_path, case)

        origImg = nib.load(img_path).get_fdata()
        origMask = nib.load(mask_path).get_fdata()

        for i in range(origImg.shape[2]):
            img = origImg[:, :, i, TIME] if origImg.ndim == 4 else origImg[:, :, i]
            img_mask = origMask[:, :, i]
            img, img_mask = _process_image_and_mask(img, img_mask, only_a, only_b, only_c, only_d)

            # ✅ Skip empty masks
            if leaveEmpty and img_mask.sum() == 0:
                continue

            imgs.append(img)
            masks.append(img_mask)
            ids.append(case.replace(".nii.gz", f"_slice{i}_pred"))

    return np.array(imgs), np.array(masks), ids
