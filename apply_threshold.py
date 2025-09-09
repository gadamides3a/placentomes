import nibabel as nib
import os
import numpy as np

predictions_folder = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/nnUNet3d_5fold_tests"
output_folder = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/nnUNet3d_5fold_tests_postprocessing"

threshold_value = 0.5

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for filename in os.listdir(predictions_folder):
    if filename.endswith(".nii.gz"):
        img_path = os.path.join(predictions_folder, filename)
        img = nib.load(img_path)
        img_data = img.get_fdata()

        print(img_data)

        binary_array = (img_data > threshold_value).astype(np.uint8)

        binary_img = nib.Nifti1Image(binary_array, img.affine)
        nib.save(binary_img, os.path.join(output_folder, filename))

print("Thresholding applied successfully.")
