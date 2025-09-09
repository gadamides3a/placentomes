import os
import nibabel as nib
from PIL import Image
import numpy as np

source_path = "C:/Users/George/Desktop/AI_UniSA_group"
dest_path = "C:/Users/George/Desktop/NII_rotated"

for folder in os.listdir(source_path):
    os.makedirs(dest_path + "/" + folder, exist_ok=True)

    for timepoints in os.listdir(source_path + "/" + folder):
        os.makedirs(dest_path + "/" + folder + "/" + timepoints, exist_ok=True)

        i = 0

    #
    #     images3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "v20" in file][0]
    #     masks3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "mask" in file][0]
    #
    #     images = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + images3d)
    #     masks= nib.load(source_path + "/" + folder + "/" + timepoints + "/" + masks3d)
    #
    #     images_data = images.get_fdata()
    #     masks_data = masks.get_fdata()
    #
    #     for i in range(images_data.shape[2]):
    #         slice_image = images_data[:, :, i]
    #         slice_mask = masks_data[:, :, i]
    #
    #         slice_mask[slice_mask > 0] = np.max(slice_mask)
    #
    #         if (images.header['dim'][1]==384):
    #             slice_image = np.rot90(slice_image, k=1)
    #             slice_mask = np.rot90(slice_mask, k=1)
    #
    #         affine = np.eye(4)
    #
    #         nifti_image = nib.Nifti1Image(slice_image, affine)
    #         nifti_mask = nib.Nifti1Image(slice_mask, affine)
    #
    #         nib.save(nifti_image, dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + '.nii')
    #         nib.save(nifti_mask, dest_path + "/" + folder + "/" + timepoints + "/" + str(i) + '_mask.nii')

        images3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "v20" in file][0]
        masks3d = [file for file in os.listdir(source_path + "/" + folder + "/" + timepoints) if "mask" in file][0]

        images = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + images3d)
        masks = nib.load(source_path + "/" + folder + "/" + timepoints + "/" + masks3d)

        images_data = images.get_fdata()
        masks_data = masks.get_fdata()

        for j in range(images_data.shape[2]):
            slice_image = images_data[:, :, j]
            slice_mask = masks_data[:, :, j]

            slice_mask[slice_mask > 0] = np.max(slice_mask)

            if (images.header['dim'][1] == 384):
                slice_image = np.rot90(slice_image, k=1)
                slice_mask = np.rot90(slice_mask, k=1)

            affine = np.eye(4)

            nifti_image = nib.Nifti1Image(slice_image, affine)
            nifti_mask = nib.Nifti1Image(slice_mask, affine)

            nib.save(nifti_image, dest_path + "/" + folder + "/" + timepoints + "/" + str(i+j) + '.nii')
            nib.save(nifti_mask, dest_path + "/" + folder + "/" + timepoints + "/" + str(i+j) + '_mask.nii')

        i += 1




