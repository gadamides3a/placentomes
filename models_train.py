from __future__ import print_function

import os
from time import time

import cv2
import tensorflow
import numpy as np
from matplotlib import pyplot as plt
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras import backend as K

from attUnet import attentionunet
from augmentation import augmentation
from load_data_NII import load_train_data, load_val_data, load_test_data
import segmentation_models as sm
from segmentation_models import get_preprocessing
from segmentation_models.losses import binary_crossentropy, DiceLoss
from tensorflow.keras.layers import Input, Conv2D, Concatenate, UpSampling2D, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50
from keras_unet_collection import models

sm.set_framework('tf.keras')

sm.framework()

config = tensorflow.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tensorflow.compat.v1.Session(config=config)

K.set_image_data_format('channels_last')  # tensorflow dimension ordering in this code

img_rows = 256
img_cols = 256

e = K.epsilon()
ALPHA = 0.5 # < 0.5 penalises FP more, > 0.5 penalises FN more
CE_RATIO = 0.5
smooth = 1e-5

def ZscoreNormalization(set):
    i = 0
    for imt in set:
        mean = np.mean(imt)
        std = np.std(imt)

        set[i] = (imt-mean)/std
        i += 1

    return set

def scaleMaskZeroToOne(set):
    i = 0
    for imt in set:
        if np.max(set[i]) != 0:
            set[i] /= np.max(set[i])
        i += 1

    return set


def dice_coef(y_true, y_pred):
    intersection = tensorflow.reduce_sum(y_true * y_pred)
    union = tensorflow.reduce_sum(y_true) + tensorflow.reduce_sum(y_pred)

    return (2.0 * intersection + smooth) / (union + smooth)



def Combo_loss(targets, inputs):
    targets = K.flatten(targets)
    inputs = K.flatten(inputs)

    intersection = K.sum(targets * inputs)
    dice = (2. * intersection + 1) / (K.sum(targets) + K.sum(inputs) + 1)
    inputs = K.clip(inputs, e, 1.0 - e)
    out = - (ALPHA * ((targets * K.log(inputs)) + ((1 - ALPHA) * (1.0 - targets) * K.log(1.0 - inputs))))
    weighted_ce = K.mean(out, axis=-1)
    combo = (CE_RATIO * weighted_ce) - ((1 - CE_RATIO) * dice)

    return combo

def dice_coef_loss(y_true, y_pred):
    return -dice_coef(y_true, y_pred)

def IoU_coef(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) - intersection + smooth)

def IoU_loss(y_true, y_pred):
    return -IoU_coef(y_true, y_pred)

def train_and_predict():
    print('-' * 40)
    print('Loading and preprocessing train data...')
    print('-' * 40)
    imgs_train, imgs_mask_train = load_train_data()

    # imgs_train, imgs_mask_train = augmentation(imgs_train, imgs_mask_train)

    validation_x, validation_y = load_val_data()

    validation_y = np.array(validation_y).astype('float32')

    validation_y = scaleMaskZeroToOne(validation_y)

    # TRAINING SET

    imgs_mask_train = np.array(imgs_mask_train).astype('float32')

    imgs_mask_train = scaleMaskZeroToOne(imgs_mask_train)


    print('-' * 30)
    print('Creating and compiling model...')
    print('-' * 30)
    tensorboard = TensorBoard(log_dir="logs/{}".format(time()))

    print('-' * 30)
    print('Fitting model...')
    print('-' * 30)

    # model = models.att_unet_2d(input_size=(256, 256, 3),
    #                         filter_num=[32, 64, 128, 256, 512],
    #                        n_labels=1,
    #                        stack_num_down=2, stack_num_up=2,
    #                        activation='ReLU',
    #                        atten_activation='ReLU', attention='add',
    #                        output_activation='Sigmoid',
    #                        batch_norm=True, pool=True, unpool=True,
    #                        backbone="ResNet50", weights="imagenet",
    #                        freeze_backbone=False, freeze_batch_norm=False,
    #                        name='attunet')

    # model = models.resunet_a_2d(input_size=(256, 256, 1), filter_num=[32, 64, 128, 256, 512], dilation_num=[1, 3, 15, 31],
    #                             n_labels=1, activation="ReLU", output_activation="Sigmoid")

    model = models.unet_3plus_2d(input_size=(256, 256, 3),
                            filter_num_down=[32, 64, 128, 256, 512],
                            stack_num_down=2, stack_num_up=2,
                            n_labels=1, deep_supervision=False, weights="imagenet",
                            freeze_backbone=False, batch_norm=True, freeze_batch_norm=False)

    # plt.imshow(imgs_train[0])
    # plt.show()
    # plt.imshow(imgs_mask_train[0], cmap="gray")
    # plt.show()
    # exit(0)

    # model = models.unet_plus_2d(input_size=(256, 256, 3),
    #                           filter_num=[32, 64, 128, 256, 512],
    #                          n_labels=1, backbone="ResNet50", weights="imagenet",
    #                            freeze_backbone=False, freeze_batch_norm=False)

    # model = models.r2_unet_2d(input_size=(256, 256, 3),
    #                           filter_num=[32, 64, 128, 256, 512],
    #                          n_labels=1)

    # Compile the model
    model.compile(optimizer=tensorflow.keras.optimizers.Adam(lr=1e-4), loss=dice_coef_loss, metrics=[dice_coef])

    model.fit(imgs_train, imgs_mask_train, batch_size=1, epochs=100, verbose=1, shuffle=True,
              validation_data=(validation_x, validation_y),
              callbacks=[tensorboard])

    model.save_weights('weights.h5')

    print('-' * 30)
    print('Loading and preprocessing test data...')
    print('-' * 30)
    imgs_test, imgs_id_test = load_test_data()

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
