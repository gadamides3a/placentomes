import os
import nibabel as nib
from PIL import Image
import numpy as np

first = "C:/Users/George/Desktop/AI_UniSA/2019012_presurgery_placentomes/2019012decide_v20.nii.gz"
second = "C:/Users/George/Desktop/AI_UniSA/CX003_late_gestation_placentomes/CX003decide_v20.nii.gz"
third = "C:/Users/George/Desktop/AI_UniSA/CX003_late_gestation_placentomes/CX003decide_v20_edited.nii.gz"

fnii = nib.load(first)
snii = nib.load(second)

print(fnii.get_fdata().shape)
print(snii.get_fdata().shape)
exit(0)

print(fnii.header)
print(snii.header)

snii.header['dim'][1] = 308
snii.header['dim'][2] = 384

snii.to_filename("C:/Users/George/Desktop/AI_UniSA/CX003_late_gestation_placentomes/CX003decide_v20_edited.nii.gz")