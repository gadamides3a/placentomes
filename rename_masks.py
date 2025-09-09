import os
import gzip
import nibabel as nib

base_data_path = "C:/Users/George/Desktop/AI_UniSA_v2"


def compress_nii_to_gz(nii_path):
    """Compress .nii file to .nii.gz using nibabel and gzip."""
    try:
        # Load the NIfTI image
        img = nib.load(nii_path)
        new_gz_path = nii_path + ".gz"

        # Open the .nii file and compress it using gzip
        with open(nii_path, 'rb') as f_in:
            with gzip.open(new_gz_path, 'wb') as f_out:
                # Write the content to the gzip file
                f_out.writelines(f_in)

        print(f"Compressed: {nii_path} -> {new_gz_path}")
        os.remove(nii_path)  # Optional: Remove the original .nii file after compression
    except Exception as e:
        print(f"Failed to compress {nii_path}: {e}")

def rename_and_compress_files(base_path):
    for root, _, files in os.walk(base_path):
        for file in files:
            old_path = os.path.join(root, file)

            if file.endswith("mask.nii.gz"):
                new_path = os.path.join(root, "mask.nii.gz")
            elif file.endswith("masktype.nii"):
                compress_nii_to_gz(old_path)
                continue
            else:
                continue

            try:
                os.rename(old_path, new_path)
                print(f"Renamed: {old_path} -> {new_path}")
            except Exception as e:
                print(f"Failed to rename {old_path}: {e}")


rename_and_compress_files(base_data_path)
