from __future__ import print_function

import os
from time import time

import cv2
import tensorflow as tf
import numpy as np
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
from keras_unet_collection import models
import random

from augmentation_multiple import augmentation_multiple
from load_data_multiclass import load_train_data, load_val_data, load_test_data

from segmentation_models.losses import DiceLoss

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)

K.set_image_data_format('channels_last')  # tensorflow dimension ordering in this code

img_rows = 256
img_cols = 256

def class0(y_true, y_pred):
    y_true_i = y_true[..., 0]
    y_pred_i = y_pred[..., 0]
    return dice_coefficient(y_true_i, y_pred_i)


def class1(y_true, y_pred):
    y_true_i = y_true[..., 1]
    y_pred_i = y_pred[..., 1]
    return dice_coefficient(y_true_i, y_pred_i)


def class2(y_true, y_pred):
    y_true_i = y_true[..., 2]
    y_pred_i = y_pred[..., 2]
    return dice_coefficient(y_true_i, y_pred_i)


def class3(y_true, y_pred):
    y_true_i = y_true[..., 3]
    y_pred_i = y_pred[..., 3]
    return dice_coefficient(y_true_i, y_pred_i)


# Dice coefficient calculation for a single class
def dice_coefficient(y_true, y_pred, axis=(1, 2)):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axis)
    union = tf.reduce_sum(y_true + y_pred, axis=axis)
    dice = tf.reduce_mean((2. * intersection + tf.keras.backend.epsilon()) / (union + tf.keras.backend.epsilon()))
    return dice

# Weighted Dice loss for multi-class segmentation
def weighted_dice_loss(class_weights, num_classes):
    def loss(y_true, y_pred):
        dice = 0
        for i in range(num_classes):  # Iterate over all classes except background
            y_true_i = y_true[..., i]
            y_pred_i = y_pred[..., i]
            dice -= class_weights[i] * dice_coefficient(y_true_i, y_pred_i)

        return dice

    return loss

# Example usage:
class_weights = [0.25, 0.25, 0.25, 0.25]  # Adjust weights according to class importance
num_classes = 4  # Number of classes (excluding background)

# Define custom weighted Dice loss function
def custom_loss(y_true, y_pred):
    return weighted_dice_loss(class_weights, num_classes)(y_true, y_pred)

# Example of using a single function for class-specific Dice coefficient calculation
def class_dice_coefficient(class_index, y_true, y_pred, axis=(1, 2), smooth=1e-10):
    y_true_i = tf.cast(y_true[..., class_index], tf.float32)
    y_pred_i = tf.cast(y_pred[..., class_index], tf.float32)
    intersection = tf.reduce_sum(y_true_i * y_pred_i, axis=axis)
    union = tf.reduce_sum(y_true_i + y_pred_i, axis=axis)
    dice = tf.reduce_mean((2. * intersection + smooth) / (union + smooth))
    return dice

def train_and_predict():
    print('-' * 40)
    print('Loading and preprocessing train data...')
    print('-' * 40)
    imgs_train, imgs_mask_train = load_train_data()

    validation_x, validation_y = load_val_data()

    # imgs_mask_train = np.where(imgs_mask_train > 0, 1.0, 0.0)
    # validation_y = np.where(validation_y > 0, 1.0, 0.0)

    imgs_train, imgs_mask_train = augmentation_multiple(imgs_train, imgs_mask_train, img_rows, img_cols)  # Data Augmentation

    print('-' * 30)
    print('Creating and compiling model...')
    print('-' * 30)
    tensorboard = TensorBoard(log_dir="logs/{}".format(time()))

    print('-' * 30)
    print('Fitting model...')
    print('-' * 30)

    # Shuffle train set
    indices = np.arange(len(imgs_train))
    np.random.shuffle(indices)
    imgs_train = imgs_train[indices]
    imgs_mask_train = imgs_mask_train[indices]

    # Shuffle Validation set
    indices2 = np.arange(len(validation_x))
    np.random.shuffle(indices2)
    validation_x = validation_x[indices2]
    validation_y = validation_y[indices2]

    # Plot train and val samples
    for i in range(0, 5):
        randomimg = random.randint(2500, 3000)
        plt.imshow(imgs_train[randomimg], cmap='gray')
        plt.show()
        plt.imshow(imgs_mask_train[randomimg, :, :, 1], cmap='gray')
        plt.show()

    plt.imshow(validation_x[120], cmap='gray')
    plt.show()
    plt.imshow(validation_y[120, : ,: ,2], cmap='gray')
    plt.show()

    print(imgs_train.shape)
    print(imgs_mask_train.shape)

    ##################################################################################
    # imgs_train = np.concatenate((imgs_train, validation_x))
    # imgs_mask_train = np.concatenate((imgs_mask_train, validation_y))
    ##################################################################################

    # Create the model
    # dilation_num=[1, 3, 15, 31],
    model = models.unet_plus_2d(filter_num=[32, 64, 128, 256, 512], n_labels=4, input_size=(256, 256, 3),
                           backbone="VGG19", weights="imagenet", freeze_backbone=False,
                           batch_norm=True, freeze_batch_norm=False, output_activation="Sigmoid")

    # Compile the model
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss=custom_loss,
                  metrics=[class0,
                           class1,
                           class2,
                           class3])

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath="./checkpoint/best_weights.h5",
        monitor='val_loss',
        verbose=100,
        save_best_only=True,
        save_weights_only=False,
        mode='auto',
        save_freq='epoch',
        initial_value_threshold=None
    )

    model.fit(imgs_train, imgs_mask_train, batch_size=32,
              epochs=100, verbose=1, shuffle=False,
              validation_data=(validation_x, validation_y),
              callbacks=[tensorboard, checkpoint])

    model.save_weights('weights.h5')

    print('-' * 30)
    print('Loading and preprocessing test data...')
    print('-' * 30)
    imgs_test, imgs_id_test = load_test_data()

    # TEST SET
    imgs_test = np.array(imgs_test).astype('float32')

    print('-' * 30)
    print('Loading saved weights...')
    print('-' * 30)
    model.load_weights('weights.h5')

    print('-' * 30)
    print('Predicting masks on test data...')
    print('-' * 30)
    imgs_mask_test = model.predict(imgs_test, verbose=1)

    print('-' * 30)
    print('Saving predicted masks to files...')
    print('-' * 30)
    pred_dir = 'resss'
    if not os.path.exists(pred_dir):
        os.mkdir(pred_dir)
    for image, image_id in zip(imgs_mask_test, imgs_id_test):
        image = np.array(image * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(pred_dir, image_id + '.png'), image, )


if __name__ == '__main__':
    train_and_predict()
