import os

import cv2
import nibabel as nib
from PIL import Image
import numpy as np

source_path = "C:/Users/George/Desktop/AI_UniSA_group"
dest_path = "C:/Users/George/Desktop/NIIrotated"

for folder in os.listdir(source_path):
    os.makedirs(dest_path + "/" + folder, exist_ok=True)

    for timepoints in os.listdir(source_path + "/" + folder):
        os.makedirs(dest_path + "/" + folder + "/" + timepoints, exist_ok=True)

        images3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "v20" in file][0]
        masks3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "mask" in file][0]

        images = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + images3d)
        masks= nib.load(source_path + "/" + folder + "/" + timepoints + "/" + masks3d)

        images_data = images.get_fdata()
        masks_data = masks.get_fdata()

        i = 0
        for i in range(images_data.shape[2]):
            slice_image = np.array(images_data[:, :, i])
            slice_mask = np.array(masks_data[:, :, i]).astype('uint8')

            min_value = np.min(slice_image)
            max_value = np.max(slice_image)
            normalized_data = (slice_image - min_value) * 255 / (max_value - min_value)
            slice_image = normalized_data.astype(np.uint8)

            slice_mask[slice_mask > 0] = 255

            if (images.header['dim'][1]==384):
                slice_image = np.rot90(slice_image, k=1)
                slice_mask = np.rot90(slice_mask, k=1)

            image = Image.fromarray(slice_image).convert('L')
            mask = Image.fromarray(slice_mask).convert('L')

            image.save(dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + ".png")
            mask.save(dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + "_mask.png")

            i += 1




