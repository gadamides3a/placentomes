from keras_unet_collection import models
import nibabel as nib
import cv2
import numpy as np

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


model = models.unet_2d(filter_num=[32, 64, 128, 256, 512], n_labels=4, input_size=(256, 256, 3),
                       backbone="VGG19", weights="imagenet", freeze_backbone=True,
                       batch_norm=True, freeze_batch_norm=False, output_activation="Sigmoid")

model.load_weights("./checkpoint/weightss.h5")

original_nifti = nib.load("C:/Users/George/Desktop/AI_UniSA_latest_splitted/test/1_1.nii.gz")
data = original_nifti.get_fdata()


for i in range(0, data.shape[2]):
    slice = data[:, :, i, 0]

    img = cv2.resize(slice, (256, 256), interpolation=cv2.INTER_LINEAR)

    img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

    img = GrayscaleTo3Channels(img)

    img = np.expand_dims(img, axis=-1)  # Add 1 to the number of images dimension
    img = np.expand_dims(img, axis=0)  # Add batch dimension

    prediction = model.predict(img)

    print(prediction.shape)

    # prediction = np.squeeze(prediction)
    # prediction = np.array(prediction * 255).astype(np.uint8)
    #
    # # plt.imshow(prediction, "gray")
    # # plt.show()
    #
    # prediction_3d[:, :, i] = cv2.resize(prediction, (data.shape[1], data.shape[0]), interpolation=cv2.INTER_LINEAR)

