from __future__ import print_function

import os
import cv2
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

data_path = "C:/Users/George/Desktop/AI_UniSA_new_splitted/"

IMG_SIZE = 256

INPUT_SHAPE = (IMG_SIZE, IMG_SIZE)

G3C = True


def load_train_data_4d():
    train_data_path = data_path + 'train'
    images = os.listdir(train_data_path)
    total = int(len(images) / 2)

    img_4d = []
    imgs_mask = []

    totali = 0
    print('-' * 30)
    print('Loading training images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        image_mask_name = image_name.split('.')[0] + '_masktype.nii.gz'

        origImg = nib.load(train_data_path + "/" + image_name).get_fdata()

        if origImg.shape[3] == 31:
            for i in range(0, origImg.shape[2]):

                img_3d = []

                img_mask = nib.load(train_data_path + "/" + image_mask_name).get_fdata()[:, :, i]
                img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
                if (img_mask.max() > 1):
                    img_mask = ((img_mask - img_mask.min()) / (img_mask.max() - img_mask.min()) * 255).astype(
                        np.uint8)


                for j in range(0, 31):
                    img = origImg[:, :, i, j]

                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

                    img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

                    img_3d.append(img)

                img_4d.append(img_3d)
                imgs_mask.append(img_mask)

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    print(np.array(img_4d).shape)
    return np.array(img_4d), np.array(imgs_mask)


def load_val_data_4d():
    validation_data_path = data_path + 'validation'
    images = os.listdir(validation_data_path)
    total = int(len(images) / 2)

    img_4d = []
    imgs_mask = []

    totali = 0
    print('-' * 30)
    print('Loading validation images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        image_mask_name = image_name.split('.')[0] + '_masktype.nii.gz'

        origImg = nib.load(validation_data_path + "/" + image_name).get_fdata()


        if origImg.shape[3] == 31:
            for i in range(0, origImg.shape[2]):

                img_3d = []

                img_mask = nib.load(validation_data_path + "/" + image_mask_name).get_fdata()[:, :, i]
                img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
                if (img_mask.max() > 1):
                    img_mask = ((img_mask - img_mask.min()) / (img_mask.max() - img_mask.min()) * 255).astype(
                        np.uint8)

                for j in range(0, 31):
                    img = origImg[:, :, i, j]

                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

                    img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

                    img_3d.append(img)

                img_4d.append(img_3d)
                imgs_mask.append(img_mask)

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    print(np.array(img_4d).shape)
    return np.array(img_4d), np.array(imgs_mask)


def load_test_data_4d():
    test_data_path = data_path + 'test'
    images = os.listdir(test_data_path)
    total = int(len(images) / 2)

    img_4d = []

    imgs_id = []

    totali = 0
    print('-' * 30)
    print('Loading test images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        origImg = nib.load(test_data_path + "/" + image_name).get_fdata()

        if origImg.shape[3] == 31:
            for i in range(0, origImg.shape[2]):

                img_3d = []

                for j in range(0, 31):
                    img = origImg[:, :, i, j]

                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

                    img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

                    img_3d.append(img)

                imgs_id.append(image_name[:-7] + "_" + str(i) + "_pred")
                img_4d.append(img_3d)

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    print(np.array(img_4d).shape)
    return np.array(img_4d)