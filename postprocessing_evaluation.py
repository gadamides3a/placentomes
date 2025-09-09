import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# === Update these paths ===
GT_LABELS_FOLDER = r"C:\Users\George\Desktop\nnUNet_raw\Dataset015_Placentomes_v6\labelsTs"
PRED_FOLDER = r"C:\Users\George\Desktop\nnUNet_raw\Dataset015_Placentomes_v6\3d_5fold_fullres_predictions\yolo"

gt_files = sorted([f for f in os.listdir(GT_FOLDER) if f.endswith(".nii.gz")])
pred_files = sorted([f for f in os.listdir(PRED_FOLDER) if f.endswith(".nii.gz")])

all_gt = []
all_pred = []

# === Combine All Voxels for Confusion Matrix ===
for fname in gt_files:
    if fname in pred_files:
        gt_path = os.path.join(GT_FOLDER, fname)
        pred_path = os.path.join(PRED_FOLDER, fname)

        gt = nib.load(gt_path).get_fdata().astype(np.uint8)
        pred = nib.load(pred_path).get_fdata().astype(np.uint8)

        all_gt.extend(gt.flatten())
        all_pred.extend(pred.flatten())
    else:
        print(f"Missing prediction for {fname}")

# === Create Confusion Matrix ===
labels = [0, 1, 2]  # 0 = Background, 1 & 2 = Classes
cm = confusion_matrix(all_gt, all_pred, labels=labels)

# === Visualize ===
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Ground Truth")
plt.title("3-Class Confusion Matrix (Background, Class 1, Class 2)")
plt.tight_layout()
plt.savefig("confusion_matrix_yolo_style.png", dpi=300)
plt.show()
