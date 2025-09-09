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

# ✅ use the updated loader
from load_train_val_data_nnunet import load_train_val_data, load_test_data
from augmentation_albumentations import augmentation_albumentations

from sklearn.metrics import jaccard_score, f1_score


def dice_loss(y_true, y_pred, smooth=1e-6):
    # Flatten per sample
    y_true_f = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred_f = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])

    gt_sum = tf.reduce_sum(y_true_f, axis=1)
    pred_sum = tf.reduce_sum(y_pred_f, axis=1)

    dice = (2. * tf.reduce_sum(y_true_f * y_pred_f, axis=1) + smooth) / (gt_sum + pred_sum + smooth)

    # Empty GT slices
    empty_gt_mask = tf.cast(gt_sum == 0, tf.float32)
    empty_loss = tf.where(pred_sum == 0, 0.0, 1.0)  # 0 if prediction empty, 1 if prediction non-empty

    # Non-empty GT slices
    non_empty_loss = 1.0 - dice

    # Combine
    loss_per_sample = empty_gt_mask * empty_loss + (1 - empty_gt_mask) * non_empty_loss

    return tf.reduce_mean(loss_per_sample)


def dice_metric(y_true, y_pred):
    return 1.0 - dice_loss(y_true, y_pred)


def evaluate_predictions(preds, gts):
    dice_scores = []
    iou_scores = []

    for pred, gt in zip(preds, gts):
        pred_bin = (pred > 0.5).astype(np.uint8).flatten()
        gt_bin = (gt > 0).astype(np.uint8).flatten()

        gt_sum = np.sum(gt_bin)
        pred_sum = np.sum(pred_bin)

        if gt_sum == 0:
            dice_scores.append(1.0 if pred_sum == 0 else 0.0)
            iou_scores.append(1.0 if pred_sum == 0 else 0.0)
            continue

        # Normal Dice and IoU
        dice_scores.append(f1_score(gt_bin, pred_bin))
        iou_scores.append(jaccard_score(gt_bin, pred_bin))

    print(f"Mean Dice: {np.mean(dice_scores):.4f}")
    print(f"Mean IoU : {np.mean(iou_scores):.4f}")
    return dice_scores, iou_scores


# GPU config
config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)

K.set_image_data_format('channels_last')

img_rows = 256
img_cols = 256


def train_and_predict():
    print('-' * 40)
    print('Loading and preprocessing train/val data...')
    print('-' * 40)

    imgs_train, imgs_mask_train, validation_x, validation_y = load_train_val_data(only_a=True, only_b=True, only_c=True,
                                                                                  only_d=True)

    print("Train masks unique values:", np.unique(imgs_mask_train))
    print("Val masks unique values:", np.unique(validation_y))

    # binarize masks
    imgs_mask_train = np.where(imgs_mask_train > 0, 1.0, 0.0)
    validation_y = np.where(validation_y > 0, 1.0, 0.0)

    # augment training data only
    imgs_train, imgs_mask_train = augmentation_albumentations(imgs_train, imgs_mask_train, img_rows, img_cols)

    print('-' * 30)
    print('Creating and compiling model...')
    print('-' * 30)

    tensorboard = TensorBoard(log_dir="logs/{}".format(time()))

    # plot some samples
    for i in range(3):
        idx = random.randint(0, len(imgs_train) - 1)
        plt.imshow(imgs_train[idx], cmap='gray')
        plt.show()
        plt.imshow(imgs_mask_train[idx], cmap='gray')
        plt.show()

    plt.imshow(validation_x[0], cmap='gray')
    plt.show()
    plt.imshow(validation_y[0], cmap='gray')
    plt.show()

    # Create the model
    model = models.unet_2d(
        filter_num=[8, 16, 32, 64, 128],
        n_labels=1,
        input_size=(img_rows, img_cols, 3),
        batch_norm=True,
        freeze_batch_norm=False,
        freeze_backbone=False,
        backbone="VGG19",
        weights="imagenet",
        output_activation="Sigmoid"
    )

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=dice_loss,
        metrics=[dice_metric]
    )

    # Make sure checkpoint dir exists
    os.makedirs("./checkpoint", exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath="./checkpoint/best_weights.h5",
        monitor='val_dice_metric',
        verbose=1,
        save_best_only=True,
        save_weights_only=False,
        mode='auto'
    )

    print('-' * 30)
    print('Fitting model...')
    print('-' * 30)

    # shuffle training set
    indices = np.arange(len(imgs_train))
    np.random.shuffle(indices)
    imgs_train = imgs_train[indices]
    imgs_mask_train = imgs_mask_train[indices]

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',  # monitor validation loss
        factor=0.5,  # reduce LR by half
        patience=2,  # wait 3 epochs with no improvement
        verbose=1,
        min_lr=1e-6  # do not reduce below this LR
    )

    model.fit(
        imgs_train, imgs_mask_train,
        batch_size=32,
        epochs=20,
        verbose=1,
        shuffle=False,
        validation_data=(validation_x, validation_y),
        callbacks=[tensorboard, checkpoint, reduce_lr]
    )

    model.save_weights('weights.h5')

    print('-' * 30)
    print('Loading and preprocessing test data...')
    print('-' * 30)
    imgs_test, lbls_test, imgs_id_test = load_test_data(only_a=True, only_b=True, only_c=True, only_d=True)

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
    pred_dir = 'unet_results'
    os.makedirs(pred_dir, exist_ok=True)

    for image, image_id in zip(imgs_mask_test, imgs_id_test):
        image = np.array(image * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(pred_dir, image_id + '.png'), image)

    print('-' * 30)
    print('Evaluating on test data...')
    print('-' * 30)
    # resize preds to match gt if needed
    lbls_test = np.where(np.array(lbls_test) > 0, 1.0, 0.0)
    imgs_mask_test_bin = (imgs_mask_test > 0.5).astype(np.uint8)

    evaluate_predictions(imgs_mask_test_bin, lbls_test)


if __name__ == '__main__':
    train_and_predict()
