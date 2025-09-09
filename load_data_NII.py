from __future__ import print_function

import os
import random

import cv2
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

data_path = "C:/Users/George/Desktop/Placentomes_20%test_2500limit/"

IMG_SIZE = 256

TIME = 0

limit = 2500

INPUT_SHAPE = (IMG_SIZE, IMG_SIZE)

G3C = True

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


def load_train_data(only_a=False, only_b=False, only_c=False, only_d=False):
    train_data_path = data_path + 'train'
    images = os.listdir(train_data_path)
    total = int(len(images) / 2)

    imgs = []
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

        for i in range(0, origImg.shape[2]):
            img = origImg[:, :, i]
            img_mask = nib.load(train_data_path + "/" + image_mask_name).get_fdata()[:, :, i]

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            img[img > limit] = limit

            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

            # if (img_mask.max() > 0):
            #     img_mask = ((img_mask - img_mask.min()) / (img_mask.max() - img_mask.min()) * 255).astype(np.uint8)

            mask = np.zeros_like(img_mask, dtype=int)

            if only_a:
                mask |= np.where((np.array(img_mask) == 1.), 1, 0)

            if only_b:
                mask |= np.where((np.array(img_mask) == 2.), 1, 0)

            if only_c:
                mask |= np.where((np.array(img_mask) == 3.), 1, 0)

            if only_d:
                mask |= np.where((np.array(img_mask) == 4.), 1, 0)

            img_mask = mask

            img_mask = img_mask.astype(np.uint8)

            if G3C:
                img = GrayscaleTo3Channels(img)

            imgs.append(img)
            imgs_mask.append(img_mask)

            # if i == 0:
            #     if np.sum(img_mask)>10000:
            #         print(image_name)
            #         plt.imshow(img, cmap='gray')
            #         plt.show()
            #         plt.imshow(img_mask, cmap='gray')
            #         plt.show()

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    return np.array(imgs), np.array(imgs_mask)


def load_val_data(only_a=False, only_b=False, only_c=False, only_d=False):
    validation_data_path = data_path + 'validation'
    images = os.listdir(validation_data_path)
    total = int(len(images) / 2)

    imgs = []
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

        for i in range(0, origImg.shape[2]):
            img = origImg[:, :, i]
            img_mask = nib.load(validation_data_path + "/" + image_mask_name).get_fdata()[:, :, i]

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            img[img > limit] = limit

            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

            # if (img_mask.max() > 0):
            #     img_mask = ((img_mask - img_mask.min()) / (img_mask.max() - img_mask.min()) * 255).astype(np.uint8)

            mask = np.zeros_like(img_mask, dtype=int)

            if only_a:
                mask |= np.where((np.array(img_mask) == 1.), 1, 0)

            if only_b:
                mask |= np.where((np.array(img_mask) == 2.), 1, 0)

            if only_c:
                mask |= np.where((np.array(img_mask) == 3.), 1, 0)

            if only_d:
                mask |= np.where((np.array(img_mask) == 4.), 1, 0)

            img_mask = mask

            img_mask = img_mask.astype(np.uint8)

            if G3C:
                img = GrayscaleTo3Channels(img)

            imgs.append(img)
            imgs_mask.append(img_mask)

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    return np.array(imgs), np.array(imgs_mask)


def load_test_data():
    test_data_path = data_path + 'test'
    images = os.listdir(test_data_path)
    total = int(len(images) / 2)

    imgs = []

    imgs_id = []

    print('-' * 30)
    print('Loading test images...')
    print('-' * 30)

    totali = 0
    for image_name in images:

        if 'mask' in image_name:
            continue

        origImg = nib.load(test_data_path + "/" + image_name).get_fdata()

        for i in range(0, origImg.shape[2]):
            img = origImg[:, :, i, TIME]

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            img[img > limit] = limit

            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)

            if G3C:
                img = GrayscaleTo3Channels(img)

            imgs.append(img)
            imgs_id.append(image_name[:-7] + "_" + str(i) + "_pred")

        totali += 1
        print('Done: {0}/{1} cases'.format(totali, total))

    return imgs, imgs_id
