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
from keras_unet_collection.losses import dice, dice_coef
import random
from tensorflow.keras import layers, models

from load_data_NII import load_train_data, load_val_data, load_test_data
from augmentation import augmentation
from load_data_NII_4D import load_train_data_4d, load_val_data_4d, load_test_data_4d

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)

K.set_image_data_format('channels_last')  # tensorflow dimension ordering in this code

img_rows = 256
img_cols = 256


def unet_model(input_shape):
    inputs = tf.keras.Input(input_shape)

    # Contracting path
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(c5)

    # Expansive path
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c6)

    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c7)

    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c8)

    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c9)

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c9)

    model = models.Model(inputs=[inputs], outputs=[outputs])

    return model



def train_and_predict():
    print('-' * 40)
    print('Loading and preprocessing train data...')
    print('-' * 40)
    imgs_train, imgs_mask_train = load_train_data_4d()

    validation_x, validation_y = load_val_data_4d()

    imgs_train = np.transpose(imgs_train, (0, 2, 3, 1))
    validation_x = np.transpose(validation_x, (0, 2, 3, 1))

    imgs_mask_train = np.where(imgs_mask_train > 0, 1.0, 0.0)
    validation_y = np.where(validation_y > 0, 1.0, 0.0)

    # imgs_train, imgs_mask_train = augmentation(imgs_train, imgs_mask_train, img_rows, img_cols)  # Data Augmentation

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
    # for i in range(0, 2):
    #     randomimg = random.randint(1500, 2000)
    #     plt.imshow(imgs_train[randomimg], cmap='gray')
    #     plt.show()
    #     plt.imshow(imgs_mask_train[randomimg], cmap='gray')
    #     plt.show()
    #
    # plt.imshow(validation_x[230], cmap='gray')
    # plt.show()
    # plt.imshow(validation_y[230], cmap='gray')
    # plt.show()

    ##################################################################################
    # imgs_train = np.concatenate((imgs_train, validation_x))
    # imgs_mask_train = np.concatenate((imgs_mask_train, validation_y))
    ##################################################################################

    # Create the model
    # dilation_num=[1, 3, 15, 31],
    # model = models.unet_2d(filter_num=[32, 64, 128, 256, 512], n_labels=1, input_size=(31, 256, 256),
    #                        output_activation="Sigmoid")

    model = unet_model((256, 256, 31))
    # Compile the model
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss=dice, metrics=[dice_coef])

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath="./checkpoint/best_weights.h5",
        monitor='val_loss',
        verbose=1,
        save_best_only=True,
        save_weights_only=False,
        mode='auto',
        save_freq='epoch',
        initial_value_threshold=None
    )

    model.fit(imgs_train, imgs_mask_train, batch_size=32,
              epochs=50, verbose=1, shuffle=True,
              validation_data=(validation_x, validation_y),
              callbacks=[tensorboard, checkpoint])

    model.save_weights('weights.h5')

    print('-' * 30)
    print('Loading and preprocessing test data...')
    print('-' * 30)
    imgs_test, imgs_id_test = load_test_data_4d()

    imgs_test = np.transpose(imgs_test, (0, 2, 3, 1))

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
