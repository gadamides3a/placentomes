import os
import shutil
import xlsxwriter
import numpy as np
import random
import os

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
base_data_path = "C:/Users/George/Desktop/AI_UniSA_latest"
# Define the base path for the destination folders
base_dest_path = "C:/Users/George/Desktop/AI_UniSA_all"

os.makedirs(base_dest_path, exist_ok=True)
os.makedirs(base_dest_path + "/train", exist_ok=True)
os.makedirs(base_dest_path + "/validation", exist_ok=True)
os.makedirs(base_dest_path + "/test", exist_ok=True)

testCounter = 0
trainingCounter = 0
validationCounter = 0

remove_empty_folders(base_data_path)

all_patients = os.listdir(base_data_path)
test_patients = random.sample(all_patients, 0)
remaining_patients = [p for p in all_patients if p not in test_patients]
validation_patients = random.sample(remaining_patients, 0)
training_patients = [p for p in remaining_patients if p not in validation_patients]

def process_patients(patients, split_name):
    global data, trainingCounter, validationCounter, testCounter, patientCounter

    for tj in patients:
        s = ""
        patient = str(tj)

        # Assign to the appropriate split
        if split_name == "Train":
            s = "Train"
            trainingCounter += 1
        elif split_name == "Validation":
            s = "Validation"
            validationCounter += 1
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
                if "mask" not in niifile:
                    original = str(niifile)

                    print(niifile)
                    print(os.path.join(ewepath, niifile))

                    if split_name == "Train":
                        new = str(trainingCounter) + "_" + str(patientCounter)+ ".nii.gz"
                    elif split_name == "Validation":
                        new = str(validationCounter) + "_" + str(patientCounter)+ ".nii.gz"
                    else:
                        new = str(testCounter) + "_" + str(patientCounter) + ".nii.gz"

                    data = np.vstack([data, [patient, timestamp, original, new, s]])

                    if os.path.exists(base_data_path + "/"  + tj + "/" + tq + "/" + original[:-7] + "_masktype.nii.gz"):
                        data = np.vstack([data, [patient, timestamp, original[:-7] + "_masktype.nii.gz",
                                                 new[:-7] + "_masktype.nii.gz", s]])
                    else:
                        data = np.vstack([data, [patient, timestamp, original[:-7] + "_mask.nii.gz",
                                                 new[:-7] + "_masktype.nii.gz", s]])

                    patientCounter += 1
                    index += 1

patientCounter = 1  # Initialize patientCounter

# Ensure that the destination directories exist
for split_name in ["Train", "Validation", "Test"]:
    dest_dir = os.path.join(base_dest_path, split_name.lower())
    os.makedirs(dest_dir, exist_ok=True)

# Process training patients
process_patients(training_patients, "Train")
# Process validation patients
process_patients(validation_patients, "Validation")
# Process test patients
process_patients(test_patients, "Test")

print(data)
print(data.shape)

workbook = xlsxwriter.Workbook("AI_UniSA_all.xlsx")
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
        shutil.copyfile(src, dst)
    elif data[i][4] == "Validation":
        src = os.path.join(base_data_path, data[i][0], data[i][1], data[i][2])
        dst = os.path.join(base_dest_path, "validation", data[i][3])
        shutil.copyfile(src, dst)
    else:
        src = os.path.join(base_data_path, data[i][0], data[i][1], data[i][2])
        dst = os.path.join(base_dest_path, "test", data[i][3])
        shutil.copyfile(src, dst)

workbook.close()
