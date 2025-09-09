import os
import shutil
import xlsxwriter
import numpy as np
import random
import os
import nibabel as nib

def remove_empty_folders(folder_path):
    for root, dirs, files in os.walk(folder_path, topdown=False):
        for directory in dirs:
            current_dir = os.path.join(root, directory)
            if not os.listdir(current_dir):
                try:
                    os.rmdir(current_dir)
                    print("Removed empty folder: {current_dir}")
                except OSError as e:
                    print("Error: {e}")



# Initialize data as an empty NumPy array
data = np.empty((0, 5), dtype=object)

# Define the base path for the source dataset
base_data_path = "C:/Users/George/Desktop/AI_UniSA_v4"
# Define the base path for the destination folders
base_dest_path = "C:/Users/George/Desktop/Placentomes_2classes"

os.makedirs(base_dest_path, exist_ok=True)
os.makedirs(base_dest_path + "/train", exist_ok=True)
os.makedirs(base_dest_path + "/test", exist_ok=True)

testCounter = 0
trainingCounter = 0

remove_empty_folders(base_data_path)

all_patients = os.listdir(base_data_path)
sick_patients = [p for p in all_patients if p.startswith("CX")]
healthy_patients = [p for p in all_patients if not p.startswith("CX")]

# Compute 80/20 split while maintaining ratio
num_sick_test = max(1, int(0.2 * len(sick_patients)))
num_healthy_test = max(1, int(0.2 * len(healthy_patients)))

test_sick = random.sample(sick_patients, num_sick_test)
test_healthy = random.sample(healthy_patients, num_healthy_test)

train_sick = [p for p in sick_patients if p not in test_sick]
train_healthy = [p for p in healthy_patients if p not in test_healthy]

test_patients = test_sick + test_healthy
training_patients = train_sick + train_healthy


def process_patients(patients, split_name):
    global data, trainingCounter, testCounter, patientCounter

    for tj in patients:
        s = ""
        patient = str(tj)

        # Assign to the appropriate split
        if split_name == "Train":
            s = "Train"
            trainingCounter += 1
        else:
            s = "Test"
            testCounter += 1

        patientCounter = 1  # Initialize patientCounter for each group

        ewepath = os.path.join(base_data_path, tj)

        index = 0
        for tq in os.listdir(ewepath):
            timestamp = str(tq)

            case = os.listdir(os.path.join(ewepath, tq))

            for niifile in case:
                if "masktype" not in niifile:
                    original = str(niifile)

                    print(niifile)
                    print(os.path.join(ewepath, niifile))

                    if split_name == "Train":
                        new = str(trainingCounter) + "_" + str(patientCounter)+ ".nii.gz"
                    else:
                        new = str(testCounter) + "_" + str(patientCounter) + ".nii.gz"

                    data = np.vstack([data, [patient, timestamp, original, new, s]])

                    if os.path.exists(base_data_path + "/"  + tj + "/" + tq + "/" + original[:-7] + "_masktype.nii.gz"):
                        data = np.vstack([data, [patient, timestamp, original[:-7] + "_masktype.nii.gz",
                                                     new[:-7] + "_masktype.nii.gz", s]])

                    patientCounter += 1
                    index += 1

    patientCounter = 1  # Initialize patientCounter


# Ensure that the destination directories exist
for split_name in ["Train", "Test"]:
    dest_dir = os.path.join(base_dest_path, split_name.lower())
    os.makedirs(dest_dir, exist_ok=True)

# Process training patients
process_patients(training_patients, "Train")
# Process test patients
process_patients(test_patients, "Test")

print(data)
print(data.shape)

workbook = xlsxwriter.Workbook("Placentomes_2classes.xlsx")
worksheet = workbook.add_worksheet()

for i in range(0, data.shape[0]):
    worksheet.write(i, 0, data[i][0])
    worksheet.write(i, 1, data[i][1])
    worksheet.write(i, 2, data[i][2])
    worksheet.write(i, 3, data[i][3])
    worksheet.write(i, 4, data[i][4])

    if data[i][4] == "Train":
        src = os.path.join(base_data_path, data[i][0], data[i][1], data[i][2])
        dst = os.path.join(base_dest_path, "train", data[i][3])
        if "masktype" not in data[i][2]:
            img = nib.load(src)
            processed = img.get_fdata()[:, :, :, 0]
            processed[processed > 2500] = 2500
            img_first_channel = nib.Nifti1Image(processed, img.affine)
            nib.save(img_first_channel, dst)
        else:
            img = nib.load(src)
            processed = img.get_fdata()
            # processed[processed >= 1.] = 1.
            processed[(processed == 1.) | (processed == 2.)] = 1.
            processed[(processed == 3.) | (processed == 4.)] = 2.
            print(dst)
            print(np.unique(processed))
            processed_img = nib.Nifti1Image(processed, img.affine)
            nib.save(processed_img, dst)
    else:
        src = os.path.join(base_data_path, data[i][0], data[i][1], data[i][2])
        dst = os.path.join(base_dest_path, "test", data[i][3])
        if "masktype" not in data[i][2]:
            img = nib.load(src)
            processed = img.get_fdata()[:, :, :, 0]
            processed[processed > 2500] = 2500
            img_first_channel = nib.Nifti1Image(processed, img.affine)
            nib.save(img_first_channel, dst)
        else:
            img = nib.load(src)
            processed = img.get_fdata()
            # processed[processed >= 1.] = 1.
            processed[(processed == 1.) | (processed == 2.)] = 1.
            processed[(processed == 3.) | (processed == 4.)] = 2.
            print(dst)
            print(np.unique(processed))
            processed_img = nib.Nifti1Image(processed, img.affine)
            nib.save(processed_img, dst)

workbook.close()
