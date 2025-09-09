import os
import nibabel as nib
from PIL import Image
import numpy as np

source_path = "C:/Users/George/Desktop/AI_UniSA_group"
dest_path = "C:/Users/George/Desktop/eweData"

for folder in os.listdir(source_path):
    os.makedirs(dest_path + "/" + folder, exist_ok=True)

    for timepoints in os.listdir(source_path + "/" + folder):
        os.makedirs(dest_path + "/" + folder + "/" + timepoints, exist_ok=True)

        images3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "v20" in file][0]
        masks3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "mask" in file][0]

        images_data = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + images3d).get_fdata()
        masks_data = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + masks3d).get_fdata()

        i = 0
        for i in range(images_data.shape[2]):
            slice_image = images_data[:, :, i]
            slice_mask = masks_data[:, :, i]

            #slice_image = ((slice_image - np.min(images_data)) / (np.max(slice_image) - np.min(slice_image)) * 255).astype(np.uint8)
            #slice_mask = ((slice_mask - np.min(slice_mask)) / (np.max(slice_mask) - np.min(slice_mask)) * 255).astype(np.uint8)

            slice_mask[slice_mask > 0] = np.max(slice_mask)

            image = Image.fromarray(slice_image).convert('L')
            mask = Image.fromarray(slice_mask).convert('L')

            image.save(dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + ".png")
            mask.save(dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + "_mask.png")

            i += 1




