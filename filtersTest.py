import nibabel as nib
import numpy as np
import cv2
import matplotlib.pyplot as plt

MASK_OVERLAY = True
path = "C:/Users/George/Desktop/NII_rotated_v4_splitted/train/12_5.nii"
maskpath = "C:/Users/George/Desktop/NII_rotated_v4_splitted/train/12_5_mask.nii"

# LOAD MASK
mask = nib.load(maskpath)

mask_data = mask.get_fdata()

mask_img = mask_data.astype(np.uint8)

# LOAD IMAGE
image = nib.load(path)

image_data = image.get_fdata()

# NORMALIZATION
img = ((image_data - image_data.min()) / (image_data.max() - image_data.min()) * 255).astype(np.uint8)

# FILTERS
# blur
blurred_image = cv2.GaussianBlur(img, (5, 5), 0)

# Apply adaptive thresholding to create a binary image
binary_image = cv2.adaptiveThreshold(blurred_image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)

# median blur
binary_image = cv2.medianBlur(binary_image, 5)

# MASK OVERLAY
overlay = np.stack([binary_image, binary_image, binary_image], axis=-1)
overlay[mask_img > 0, 0] = 255
overlay[mask_img > 0, 1] = 0
overlay[mask_img > 0, 2] = 0

# PLOT RESULTS
plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")

if MASK_OVERLAY:
    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title("Filtered Image")
    plt.show()
else:
    plt.subplot(1, 2, 2)
    plt.imshow(binary_image, cmap="gray")
    plt.title("Filtered Image")
    plt.show()