import os
import random
import numpy as np
import xlsxwriter
import nibabel as nib


def remove_empty_folders(folder_path):
    for root, dirs, files in os.walk(folder_path, topdown=False):
        for directory in dirs:
            current_dir = os.path.join(root, directory)
            if not os.listdir(current_dir):
                try:
                    os.rmdir(current_dir)
                    print(f"Removed empty folder: {current_dir}")
                except OSError as e:
                    print(f"Error: {e}")


base_data_path = "C:/Users/George/Desktop/AI_UniSA_latest"
base_dest_path = "C:/Users/George/Desktop/Placentomes_20%test_2500limit_ac"

os.makedirs(base_dest_path, exist_ok=True)
os.makedirs(os.path.join(base_dest_path, "train"), exist_ok=True)
os.makedirs(os.path.join(base_dest_path, "validation"), exist_ok=True)
os.makedirs(os.path.join(base_dest_path, "test"), exist_ok=True)

remove_empty_folders(base_data_path)

all_patients = os.listdir(base_data_path)
random.shuffle(all_patients)
test_patients = all_patients[:11]
remaining_patients = all_patients[11:]
validation_patients = []  # Modify if needed
training_patients = remaining_patients

data = np.empty((0, 5), dtype=object)

def process_patients(patients, split_name):
    global data

    patient_counter = 1
    for patient in patients:
        patient_path = os.path.join(base_data_path, patient)
        for case in os.listdir(patient_path):
            print(case)
            case_path = os.path.join(patient_path, case)
            for niifile in os.listdir(case_path):
                nii_path = os.path.join(case_path, niifile)
                if "mask" not in niifile:
                    new_filename = f"{patient_counter}.nii.gz"
                    mask_filename = f"{patient_counter}_mask.nii.gz"
                    data = np.vstack([data, [patient, nii_path, niifile, new_filename, split_name]])

                    mask_path = os.path.join(case_path, niifile[:-7] + "_mask.nii.gz")
                    if os.path.exists(mask_path):
                        data = np.vstack([data, [patient, mask_path, niifile[:-7] + "_mask.nii.gz", mask_filename, split_name]])

                    mask_path = os.path.join(case_path, niifile[:-7] + "_masktype.nii.gz")
                    if os.path.exists(mask_path):
                        data = np.vstack([data, [patient, mask_path, niifile[:-7] + "_masktype.nii.gz", mask_filename, split_name]])

                    patient_counter += 1


process_patients(training_patients, "Train")
process_patients(validation_patients, "Validation")
process_patients(test_patients, "Test")

workbook = xlsxwriter.Workbook("Placentomes_20%test_2500limit_ac.xlsx")
worksheet = workbook.add_worksheet()

for i, row in enumerate(data):
    worksheet.write_row(i, 0, row)
    print(row)
    src = row[1]
    dst_dir = os.path.join(base_dest_path, row[4].lower())
    dst = os.path.join(dst_dir, row[3])

    img = nib.load(src)
    processed = img.get_fdata()

    print(processed.ndim)
    if processed.ndim == 4:
        processed = processed[:, :, :, 0]

    if "mask" not in row[2]:
        processed[processed > 2500] = 2500
    else:
        processed[processed > 1.] = 1.

    processed_img = nib.Nifti1Image(processed, img.affine)
    nib.save(processed_img, dst)

workbook.close()
