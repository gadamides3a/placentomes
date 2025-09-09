from __future__ import print_function

import math
import os
from time import time

import cv2
import tensorflow
from tensorflow.keras.applications.vgg19 import VGG19
from tensorflow.keras.layers import *
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, concatenate, Conv2D, MaxPooling2D, Conv2DTranspose, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
import tensorflow as tf

from augmentation import augmentation
from load_data_NII import *

config = tensorflow.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tensorflow.compat.v1.Session(config=config)

K.set_image_data_format('channels_last')  # tensorflow dimension ordering in this code

img_rows = 256
img_cols = 256

# Prev 1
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

def dice_coef(y_true, y_pred, smooth=1e-5):
    intersection = tensorflow.reduce_sum(y_true * y_pred)
    union = tensorflow.reduce_sum(y_true) + tensorflow.reduce_sum(y_pred)

    return (2.0 * intersection + 1e-10) / (union + 1e-10)

def dice_coef_loss(y_true, y_pred):
    return -dice_coef(y_true, y_pred)

def get_unet():
    inputs = Input((img_rows, img_cols, 1))

    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    conv1 = Conv2D(32, (3, 3), activation='relu', padding='same')(conv1)
    conv1 = BatchNormalization()(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
    conv2 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv2)
    conv2 = BatchNormalization()(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same')(pool2)
    conv3 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv3)
    conv3 = BatchNormalization()(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    conv4 = Conv2D(256, (3, 3), activation='relu', padding='same')(pool3)
    conv4 = Conv2D(256, (3, 3), activation='relu', padding='same')(conv4)
    conv4 = BatchNormalization()(conv4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(conv4)

    conv5 = Conv2D(512, (3, 3), activation='relu', padding='same')(pool4)
    conv5 = Conv2D(512, (3, 3), activation='relu', padding='same')(conv5)
    conv5 = BatchNormalization()(conv5)

    up6 = concatenate([Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(conv5), conv4], axis=3)
    conv6 = Conv2D(256, (3, 3), activation='relu', padding='same')(up6)
    conv6 = Conv2D(256, (3, 3), activation='relu', padding='same')(conv6)

    up7 = concatenate([Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(conv6), conv3], axis=3)
    conv7 = Conv2D(128, (3, 3), activation='relu', padding='same')(up7)
    conv7 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv7)

    up8 = concatenate([Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(conv7), conv2], axis=3)
    conv8 = Conv2D(64, (3, 3), activation='relu', padding='same')(up8)
    conv8 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv8)

    up9 = concatenate([Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(conv8), conv1], axis=3)
    conv9 = Conv2D(32, (3, 3), activation='relu', padding='same')(up9)
    conv9 = Conv2D(32, (3, 3), activation='relu', padding='same')(conv9)

    conv10 = Conv2D(1, (1, 1), activation='sigmoid')(conv9)

    model = Model(inputs=[inputs], outputs=[conv10])

    return model


def get_unet_plus_plus():
    # Input layer
    inputs = Input((256, 256, 3))

    # Contracting path
    conv1_1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1_2 = Conv2D(64, 3, activation='relu', padding='same')(conv1_1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1_2)

    conv2_1 = Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2_2 = Conv2D(128, 3, activation='relu', padding='same')(conv2_1)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2_2)

    conv3_1 = Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3_2 = Conv2D(256, 3, activation='relu', padding='same')(conv3_1)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3_2)

    # Bridge
    bridge1 = Conv2D(512, 3, activation='relu', padding='same')(pool3)
    bridge2 = Conv2D(512, 3, activation='relu', padding='same')(bridge1)

    # Expansive path
    upconv3 = UpSampling2D(size=(2, 2))(bridge2)
    concat3 = Concatenate()([conv3_2, upconv3])
    conv3_3 = Conv2D(256, 3, activation='relu', padding='same')(concat3)
    conv3_4 = Conv2D(256, 3, activation='relu', padding='same')(conv3_3)

    upconv2 = UpSampling2D(size=(2, 2))(conv3_4)
    concat2 = Concatenate()([conv2_2, upconv2])
    conv2_3 = Conv2D(128, 3, activation='relu', padding='same')(concat2)
    conv2_4 = Conv2D(128, 3, activation='relu', padding='same')(conv2_3)

    upconv1 = UpSampling2D(size=(2, 2))(conv2_4)
    concat1 = Concatenate()([conv1_2, upconv1])
    conv1_3 = Conv2D(64, 3, activation='relu', padding='same')(concat1)
    conv1_4 = Conv2D(64, 3, activation='relu', padding='same')(conv1_3)

    # Output layer
    output = Conv2D(1, 1, activation='sigmoid')(conv1_4)

    model = tensorflow.keras.Model(inputs=inputs, outputs=output)

    return model

def conv_block(x, kernelsize, filters, dropout, batchnorm=False): 
    conv = Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(x)
    if batchnorm is True:
        conv = BatchNormalization(axis=3)(conv)
    conv = Activation("relu")(conv)
    if dropout > 0:
        conv = Dropout(dropout)(conv)
    conv = Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(conv)
    if batchnorm is True:
        conv = BatchNormalization(axis=3)(conv)
    conv = Activation("relu")(conv)
    return conv


def res_conv_block(x, kernelsize, filters, dropout, batchnorm=False):
    conv1 = Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding='same')(x)
    if batchnorm is True:
        conv1 = BatchNormalization(axis=3)(conv1)
    conv1 = Activation('relu')(conv1)
    conv2 = Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding='same')(conv1)
    if batchnorm is True:
        conv2 = BatchNormalization(axis=3)(conv2)
        conv2 = Activation("relu")(conv2)
    if dropout > 0:
        conv2 = Dropout(dropout)(conv2)

    # skip connection
    shortcut = Conv2D(filters, kernel_size=(1, 1), kernel_initializer='he_normal', padding='same')(x)
    if batchnorm is True:
        shortcut = BatchNormalization(axis=3)(shortcut)
    shortcut = Activation("relu")(shortcut)
    respath = concatenate([shortcut, conv2], axis=-1)
    return respath

def gatingsignal(input, out_size, batchnorm=False):
    x = Conv2D(out_size, (1, 1), padding='same')(input)
    if batchnorm:
        x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def attention_block(x, gating, inter_shape):
    shape_x = K.int_shape(x)
    shape_g = K.int_shape(gating)
    theta_x = Conv2D(inter_shape, (2, 2), strides=(2, 2), kernel_initializer='he_normal', padding='same')(x) 
    shape_theta_x = K.int_shape(theta_x)
    phi_g = Conv2D(inter_shape, (1, 1), kernel_initializer='he_normal', padding='same')(gating)
    upsample_g = Conv2DTranspose(inter_shape, (3, 3), strides=(shape_theta_x[1] // shape_g[1], shape_theta_x[2] // shape_g[2]), kernel_initializer='he_normal', padding='same')(phi_g)
    concat_xg = add([upsample_g, theta_x])
    act_xg = Activation('relu')(concat_xg)
    psi = Conv2D(1, (1, 1), kernel_initializer='he_normal', padding='same')(act_xg)
    sigmoid_xg = Activation('sigmoid')(psi)
    shape_sigmoid = K.int_shape(sigmoid_xg)
    upsample_psi = UpSampling2D(size=(shape_x[1] // shape_sigmoid[1], shape_x[2] // shape_sigmoid[2]))(sigmoid_xg) 
    upsample_psi = Lambda(lambda x, repnum: K.repeat_elements(x, repnum, axis=3), arguments={'repnum': shape_x[3]})(upsample_psi)                          
    y = multiply([upsample_psi, x])
    result = Conv2D(shape_x[3], (1, 1), kernel_initializer='he_normal', padding='same')(y)
    attenblock = BatchNormalization()(result)
    return attenblock

def attentionunet(input_shape, dropout=0.2, batchnorm=True):
    filters = [16, 32, 64, 128, 256]
    kernelsize = 3
    upsample_size = 2

    inputs = Input(input_shape)

    # Downsampling layers    
    dn_1 = conv_block(inputs, kernelsize, filters[0], dropout, batchnorm)
    pool_1 = MaxPooling2D(pool_size=(2, 2))(dn_1)

    dn_2 = conv_block(pool_1, kernelsize, filters[1], dropout, batchnorm)
    pool_2 = MaxPooling2D(pool_size=(2, 2))(dn_2)

    dn_3 = conv_block(pool_2, kernelsize, filters[2], dropout, batchnorm)
    pool_3 = MaxPooling2D(pool_size=(2, 2))(dn_3)

    dn_4 = conv_block(pool_3, kernelsize, filters[3], dropout, batchnorm)
    pool_4 = MaxPooling2D(pool_size=(2, 2))(dn_4)

    dn_5 = conv_block(pool_4, kernelsize, filters[4], dropout, batchnorm)

    # Upsampling layers    
    gating_5 = gatingsignal(dn_5, filters[3], batchnorm)
    att_5 = attention_block(dn_4, gating_5, filters[3])
    up_5 = UpSampling2D(size=(upsample_size, upsample_size), data_format="channels_last")(dn_5)
    up_5 = concatenate([up_5, att_5], axis=3)
    up_conv_5 = conv_block(up_5, kernelsize, filters[3], dropout, batchnorm)

    gating_4 = gatingsignal(up_conv_5, filters[2], batchnorm)
    att_4 = attention_block(dn_3, gating_4, filters[2])
    up_4 = UpSampling2D(size=(upsample_size, upsample_size), data_format="channels_last")(up_conv_5)
    up_4 = concatenate([up_4, att_4], axis=3)
    up_conv_4 = conv_block(up_4, kernelsize, filters[2], dropout, batchnorm)

    gating_3 = gatingsignal(up_conv_4, filters[1], batchnorm)
    att_3 = attention_block(dn_2, gating_3, filters[1])
    up_3 = UpSampling2D(size=(upsample_size, upsample_size), data_format="channels_last")(up_conv_4)
    up_3 = concatenate([up_3, att_3], axis=3)
    up_conv_3 = conv_block(up_3, kernelsize, filters[1], dropout, batchnorm)

    gating_2 = gatingsignal(up_conv_3, filters[0], batchnorm)
    att_2 = attention_block(dn_1, gating_2, filters[0])
    up_2 = UpSampling2D(size=(upsample_size, upsample_size), data_format="channels_last")(up_conv_3)
    up_2 = concatenate([up_2, att_2], axis=3)
    up_conv_2 = conv_block(up_2, kernelsize, filters[0], dropout, batchnorm)

    conv_final = Conv2D(1, kernel_size=(1, 1))(up_conv_2)
    conv_final = BatchNormalization(axis=3)(conv_final)
    outputs = Activation('sigmoid')(conv_final)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.summary()
    return model

def train_and_predict():
    print('-' * 40)
    print('Loading and preprocessing train data...')
    print('-' * 40)
    imgs_train, imgs_mask_train = load_train_data()

    validation_x, validation_y = load_val_data()

    #imgs_train = ZscoreNormalization(imgs_train)

    #validation_x = ZscoreNormalization(validation_x)

    #imgs_train, imgs_mask_train = augmentation(imgs_train, imgs_mask_train, img_rows, img_cols)  # Data Augmentation

    validation_y = np.array(validation_y).astype('float32')

    validation_y = scaleMaskZeroToOne(validation_y)

    #validation_y /= np.max(validation_y)  # scale masks to [0, 1]

    # TRAINING SET
    #imgs_train = np.array(imgs_train).astype('float32')

    imgs_mask_train = np.array(imgs_mask_train).astype('float32')

    imgs_mask_train = scaleMaskZeroToOne(imgs_mask_train)

    print('-' * 30)
    print('Creating and compiling model...')
    print('-' * 30)
    tensorboard = TensorBoard(log_dir="logs/{}".format(time()))

    print('-' * 30)
    print('Fitting model...')
    print('-' * 30)

    # Create the U-Net++ model
    model = attentionunet(imgs_train[0].shape)


    # Compile the model
    model.compile(optimizer=tensorflow.keras.optimizers.Adam(learning_rate=1e-2), loss=dice_coef_loss,
                  metrics=[dice_coef])

    model.fit(imgs_train, imgs_mask_train, batch_size=4, epochs=50, verbose=1, shuffle=True,
              validation_data=(validation_x, validation_y),

              callbacks=[tensorboard])

    model.save_weights('weights.h5')

    print('-' * 30)
    print('Loading and preprocessing test data...')
    print('-' * 30)
    imgs_test, imgs_id_test = load_test_data()

    #imgs_test = ZscoreNormalization(imgs_test)

    # TEST SET
    #imgs_test = np.array(imgs_test).astype('float32')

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
