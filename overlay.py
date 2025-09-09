import nibabel as nib
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

slice = 13

nifti_file_path = 'C:/Users/George/Desktop/Placentomes_20%test_2500limit/test/9_2.nii.gz'
nifti_img = nib.load(nifti_file_path)
nifti_data = nifti_img.get_fdata()

nifti_slice = nifti_data[:, :, slice, 0]
nifti_slice[nifti_slice > 2500] = 2500

png_file_path = 'C:/Users/George/PycharmProjects/Placentomes/final_res/9_2_' + str(slice) + '_pred.png'
png_img = Image.open(png_file_path).convert('L')

png_resized = png_img.resize(nifti_slice.shape[::-1], Image.NEAREST)
png_resized_np = np.array(png_resized)

overlay = np.maximum(png_resized_np / 255.0, nifti_slice / nifti_slice.max())

overlay = np.rot90(overlay, k=1)

output_image = Image.fromarray((overlay * 255).astype(np.uint8))  # Scale to 0-255 and convert to uint8
output_image.save('./9_2_' + str(slice) + '_unet2d.png')