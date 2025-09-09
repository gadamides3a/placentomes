import csv
import re

logs = ""

filep1 = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/" \
       "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/" \
       "fold_0/training_log_2024_9_29_12_37_10.txt"

filep2 = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/" \
       "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/" \
       "fold_1/training_log_2024_9_29_14_08_26.txt"

filep3 = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/" \
       "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/" \
       "fold_2/training_log_2024_9_29_16_09_40.txt"

filep4 = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/" \
       "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/" \
       "fold_3/training_log_2024_10_1_10_51_59.txt"

filep5 = "C:/Users/George/Desktop/nnUNet_results/Dataset010_Placentomes_20test_2500limit/" \
       "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/" \
       "fold_4/training_log_2024_10_1_12_54_35.txt"


dice_pattern = re.compile(r'Pseudo dice \[(\d+\.\d+)\]')

with open(filep1, 'r') as file:
    file1 = file.read()
    values1 = dice_pattern.findall(file1)

with open(filep2, 'r') as file:
    file2 = file.read()
    values2 = dice_pattern.findall(file2)

with open(filep3, 'r') as file:
    file3 = file.read()
    values3 = dice_pattern.findall(file3)

with open(filep4, 'r') as file:
    file4 = file.read()
    values4 = dice_pattern.findall(file4)

with open(filep5, 'r') as file:
    file5 = file.read()
    values5 = dice_pattern.findall(file5)

print(len(values1))
print(len(values2))
print(len(values3))
print(len(values4))
print(len(values5))

output_csv = "./ema_pseudo_dice_values.csv"
with open(output_csv, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    csvwriter.writerow(['Fold 0', 'Fold 1', 'Fold 2', 'Fold 3', 'Fold 4'])
    for row in zip(values1, values2, values3, values4, values5):
        csvwriter.writerow(row)
