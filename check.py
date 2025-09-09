import nibabel as nib
import numpy as np

img_mask = nib.load("C:/Users/George/Desktop/AI_UniSA_latest_splitted/test/1_1_masktype.nii.gz").get_fdata()

print(np.unique(img_mask))