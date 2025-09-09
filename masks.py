import os
import nibabel as nib

directory = "C:/Users/George/Downloads/new masks/new masks"

for filename in os.listdir(directory):
    if filename.endswith(".nii") or filename.endswith(".nii.gz"):
        filepath = os.path.join(directory, filename)

        img = nib.load(filepath)
        data = img.get_fdata()

        data[data > 0] = 1

        new_img = nib.Nifti1Image(data, img.affine, img.header)

        savepath = filepath if filename.endswith(".nii.gz") else filepath + ".gz"
        nib.save(new_img, savepath)

        print(f"Saved modified file: {filepath}")
