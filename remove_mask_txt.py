import os

def rename_files(directory):
    for filename in os.listdir(directory):
        old_path = os.path.join(directory, filename)
        if os.path.isfile(old_path) and "_mask_0000" in filename:
            new_filename = filename.replace("_mask_0000", "")
            new_path = os.path.join(directory, new_filename)
            os.rename(old_path, new_path)
            print(f"Renamed: {old_path} -> {new_path}")

if __name__ == "__main__":
    folder_path = "C:/Users/George/Desktop/nnUNet_raw/Dataset011_Placentomes_20test_2500limit_ac/labelsTs"
    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        rename_files(folder_path)
        print("Renaming complete.")
    else:
        print("Invalid directory path.")
