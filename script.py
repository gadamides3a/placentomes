import os
import cv2
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from keras_unet_collection import models
import warnings

warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

intensity = 13

rows = 256
cols = 256

print("\nInitializing...\n")

model = models.unet_2d(filter_num=[32, 64, 128, 256, 512], n_labels=4, input_size=(256, 256, 3),
                       backbone="VGG19", weights="imagenet", freeze_backbone=True,
                       batch_norm=True, freeze_batch_norm=False, output_activation="Sigmoid")

model.load_weights('weights.h5')


def GrayscaleTo3Channels(img):
    grayscale_array = np.array(img)
    # Create an empty 3-channel array with the same dimensions
    color_array = np.empty((*grayscale_array.shape, 3), dtype=np.uint8)

    # Fill the 3 channels with the grayscale values
    color_array[:, :, 0] = grayscale_array
    color_array[:, :, 1] = grayscale_array
    color_array[:, :, 2] = grayscale_array
    # img = np.array(Image.fromarray(np.array(img), 'L').convert('RGB'))
    return color_array


for file in os.listdir():
    if (file.endswith(".nii.gz") or file.endswith(".nii")) and "prediction" not in file:

        print("File: " + file)

        original_nifti = nib.load(file)
        data = original_nifti.get_fdata()

        if len(data.shape) != 4:
            print("Incorrect file format!")
            continue

        prediction_3d = np.zeros((data.shape[0], data.shape[1], data.shape[2]))

        for i in range(0, data.shape[2]):
            slice = data[:, :, i, intensity]

            img = cv2.resize(slice, (rows, cols), interpolation=cv2.INTER_LINEAR)

            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

            img = GrayscaleTo3Channels(img)

            # plt.imshow(img, "gray")
            # plt.show()

            img = np.expand_dims(img, axis=-1)  # Add 1 to the number of images dimension
            img = np.expand_dims(img, axis=0)  # Add batch dimension

            prediction = model.predict(img)

            prediction = np.squeeze(prediction)
            prediction = np.array(prediction * 255).astype(np.uint8)

            # plt.imshow(prediction, "gray")
            # plt.show()

            prediction_3d[:, :, i] = cv2.resize(prediction, (data.shape[1], data.shape[0]), interpolation=cv2.INTER_LINEAR)


        header = original_nifti.header.copy()
        affine = original_nifti.affine
        prediction_nifti = nib.Nifti1Image(prediction_3d, affine, header)

        output_filename = file.replace(".gz", "").replace(".nii", "_prediction.nii")
        nib.save(prediction_nifti, output_filename)

        print("Prediction saved to " + output_filename + "\n")
