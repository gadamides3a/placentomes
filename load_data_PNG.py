from __future__ import print_function

import os
import cv2
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

data_path = "C:/Users/George/Desktop/PNG_rotated_splitted/"

IMG_SIZE = 256

def load_train_data():
    train_data_path = data_path + 'train'
    images = os.listdir(train_data_path)
    total = int(len(images) / 2)

    imgs = np.ndarray((total, IMG_SIZE, IMG_SIZE, 3))
    imgs_mask = []

    i = 0
    print('-' * 30)
    print('Loading training images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        image_mask_name = image_name.split('.')[0] + '_mask.png'

        img = np.array(cv2.imread(train_data_path + "/" + image_name))
        img_mask = np.array(cv2.imread(train_data_path + "/" + image_mask_name, cv2.IMREAD_GRAYSCALE), dtype=np.uint8)

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        imgs[i] = img
        imgs_mask.append(img_mask)

        if i % 100 == 0:
            print('Done: {0}/{1} images'.format(i, total))
        i += 1

    return np.array(imgs), np.array(imgs_mask)

def load_val_data():
    validation_data_path = data_path + 'validation'
    images = os.listdir(validation_data_path)
    total = int(len(images) / 2)

    imgs = np.ndarray((total, IMG_SIZE, IMG_SIZE, 3))
    imgs_mask = []

    i = 0
    print('-' * 30)
    print('Loading validation images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        image_mask_name = image_name.split('.')[0] + '_mask.png'

        img = np.array(cv2.imread(validation_data_path + "/" + image_name))
        img_mask = np.array(cv2.imread(validation_data_path + "/" + image_mask_name, cv2.IMREAD_GRAYSCALE), dtype=np.uint8)

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        img_mask = cv2.resize(img_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        img = np.array(img)
        img_mask = np.array(img_mask)

        imgs[i] = img
        imgs_mask.append(img_mask)

        if i % 100 == 0:
            print('Done: {0}/{1} images'.format(i, total))
        i += 1

    return np.array(imgs), np.array(imgs_mask)

def load_test_data():
    test_data_path = data_path + 'test'
    images = os.listdir(test_data_path)
    total = len(images)

    imgs = np.ndarray((total, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    imgs_id = []

    i = 0
    print('-' * 30)
    print('Loading test images...')
    print('-' * 30)

    for image_name in images:

        if 'mask' in image_name:
            continue

        img = np.array(cv2.imread(test_data_path + "/" + image_name))

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        img = np.array(img)

        imgs[i] = img
        imgs_id.append(image_name[:-4] + "_pred")

        if i % 100 == 0:
            print('Done: {0}/{1} images'.format(i, total))
        i += 1

    return imgs, imgs_id
