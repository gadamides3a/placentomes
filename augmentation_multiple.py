import numpy as np
import matplotlib.pyplot as plt
import cv2
import random

from PIL import Image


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


def add_gaussian_noise(image, mean=0, sigma=25):
    """
    Add Gaussian noise to an image.

    Parameters:
        image (numpy.ndarray): Input image (numpy array).
        mean (float): Mean of the Gaussian distribution (default: 0).
        sigma (float): Standard deviation of the Gaussian distribution (default: 25).

    Returns:
        numpy.ndarray: Noisy image.
    """
    # Generate Gaussian noise
    row, col = image.shape
    gauss = np.random.normal(mean, sigma, (row, col))

    # Add noise to image
    noisy_image = np.clip(image + gauss.astype(int), 0, 255).astype(np.uint8)

    return noisy_image


def augmentation_multiple(imgs_train, imgs_mask_train, img_rows, img_cols):
    print("Original Size :" + str(imgs_train.shape))

    total = imgs_train.shape[0]

    G3C = True

    # onlyLesionImages = []
    # onlyLesionImagesMasks = []
    # for q in range(0, total):
    #     if imgs_mask_train[q].sum()!=0:
    #         normalizedImg = np.zeros((img_rows, img_cols))
    #         normalizedImg = cv2.normalize(imgs_train[q], normalizedImg, 0, 255, cv2.NORM_MINMAX)
    #         onlyLesionImages.append(normalizedImg)
    #         onlyLesionImagesMasks.append(imgs_mask_train[q])
    #
    # onlyLesionImages = np.array(onlyLesionImages)
    # onlyLesionImagesMasks = np.array(onlyLesionImagesMasks)

    # new_imgs_train = onlyLesionImages
    # new_imgs_mask_train = onlyLesionImagesMasks
    #
    # total = new_imgs_train.shape[0]
    #
    # newimgRotate = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskRotate = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #         if random.random() >0.5:
    #             angle = random.randint(-45, -20)
    #         else:
    #             angle = random.randint(20, 45)
    #
    #         M = cv2.getRotationMatrix2D((int(img_rows / 2), int(img_cols / 2)), angle, 1)
    #
    #         newimgRotate[q] = cv2.warpAffine(new_imgs_train[q], M, (img_rows, img_cols))
    #         newmaskRotate[q] = cv2.warpAffine(new_imgs_mask_train[q], M, (img_rows, img_cols))
    #
    # # Flip Horizontal
    # total = new_imgs_train.shape[0]
    #
    # newimgFlip = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskFlip = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #         newimgFlip[q] = np.flip(new_imgs_train[q], axis=1)
    #         newmaskFlip[q] = np.flip(new_imgs_mask_train[q], axis=1)
    #
    # # Flip Vertically
    # total = new_imgs_train.shape[0]
    #
    # newimgFlipV = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskFlipV = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #     newimgFlipV[q] = np.flip(new_imgs_train[q], axis=0)
    #     newmaskFlipV[q] = np.flip(new_imgs_mask_train[q], axis=0)
    #
    # newimgBlur = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskBlur = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #     newimgBlur[q] = cv2.GaussianBlur(new_imgs_train[q], (5, 5), 0)
    #     newmaskBlur[q] = new_imgs_mask_train[q]

    # Random
    multiplied = 2

    new_images = np.empty((total * multiplied, 256, 256), dtype=np.uint8)
    new_masks = np.empty((total * multiplied, 256, 256, 4), dtype=np.uint8)

    if G3C:
        new_images = np.empty((total * multiplied, 256, 256, 3), dtype=np.uint8)
        new_masks = np.empty((total * multiplied, 256, 256, 4), dtype=np.uint8)

    imgs_train = imgs_train.astype(np.uint8)

    for q in range(0, total):
        for i in range(0, multiplied):

            if G3C:
                currentImg = imgs_train[q, :, :, 0]
            else:
                currentImg = imgs_train[q, :, :]

            currentMask = imgs_mask_train[q]

            if random.random() <= 0.8:
                angle = random.randint(-45, 45)

                M = cv2.getRotationMatrix2D((int(img_rows / 2), int(img_cols / 2)), angle, 1)

                currentImg = cv2.warpAffine(currentImg, M, (img_rows, img_cols))
                for j in range(4):
                    currentMask[:, :, j] = cv2.warpAffine(currentMask[:, :, j], M, (img_rows, img_cols))

            if random.random() <= 0.4:
                currentImg = np.flip(currentImg, axis=1)
                for j in range(4):
                    currentMask[:, :, j] = np.flip(currentMask[:, :, j], axis=1)

            if random.random() <= 0.2:
                currentImg = np.flip(currentImg, axis=0)
                for j in range(4):
                    currentMask[:, :, j] = np.flip(currentMask[:, :, j], axis=0)

            if random.random() <= 0.2:
                if random.random() <= 0.2:
                    currentImg = cv2.GaussianBlur(currentImg, (5, 5), 0)
                else:
                    currentImg = cv2.GaussianBlur(currentImg, (3, 3), 0)

            if random.random() <= 0.1:
                currentImg = add_gaussian_noise(currentImg)

            if G3C:
                new_images[q * multiplied + i] = GrayscaleTo3Channels(currentImg)
            else:
                new_images[q * multiplied + i] = currentImg

            new_masks[q * multiplied + i] = currentMask

    # newimgFlipV = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskFlipV = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #     newimgFlipV[q] = np.flip(new_imgs_train[q], axis=0)
    #     newmaskFlipV[q] = np.flip(new_imgs_mask_train[q], axis=0)
    #
    # newimgBlur = np.empty((new_imgs_train.shape), dtype=np.uint8)
    # newmaskBlur = np.empty((new_imgs_mask_train.shape), dtype=np.uint8)
    # for q in range(0, total):
    #     newimgBlur[q] = cv2.GaussianBlur(new_imgs_train[q], (5, 5), 0)
    #     newmaskBlur[q] = new_imgs_mask_train[q]
    # Zoom In Randomly
    # total = newimgRotate.shape[0]

    # newimgCrop = np.empty((newimgRotate.shape), dtype=np.uint8)
    # newmaskCrop = np.empty((newmaskRotate.shape), dtype=np.uint8)

    # for q in range(0, total):
    #         randomCrop = random.randint(img_rows - int(img_rows / 5), img_rows - int(img_rows / 8))
    #
    #         startY = random.randint(0, img_rows - randomCrop)
    #         startX = random.randint(0, img_cols - randomCrop)
    #
    #         ni = newimgRotate[q, startY:startY + randomCrop, startX:startX + randomCrop]
    #         nm = newmaskRotate[q, startY:startY + randomCrop, startX:startX + randomCrop]
    #
    #         newimgCrop[q] = cv2.resize(ni, (img_rows, img_cols))
    #         newmaskCrop[q] = cv2.resize(nm, (img_rows, img_cols))

    imgs_train = np.concatenate((imgs_train, new_images), axis=0)
    imgs_mask_train = np.vstack([imgs_mask_train, new_masks])
    # imgs_train = np.vstack([imgs_train, newimgFlip])
    # imgs_mask_train = np.vstack([imgs_mask_train, newmaskFlip])
    # imgs_train = np.vstack([imgs_train, newimgFlipV])
    # imgs_mask_train = np.vstack([imgs_mask_train, newmaskFlipV])
    # imgs_train = np.vstack([imgs_train, newimgBlur])
    # imgs_mask_train = np.vstack([imgs_mask_train, newmaskBlur])
    # imgs_train = np.vstack([imgs_train, newimgCrop])
    # imgs_mask_train = np.vstack([imgs_mask_train, newimgCrop])

    fig = plt.figure('Zoom')

    plt.suptitle('Zoom')

    plt.subplot(341), plt.imshow(imgs_train[2235], 'gray'), plt.title('Original Image')
    plt.axis("off")

    plt.subplot(342), plt.imshow(imgs_mask_train[2235, :, :, 0], 'gray'), plt.title('Original Mask')
    plt.axis("off")

    plt.subplot(343), plt.imshow(imgs_train[2236], 'gray'), plt.title('Rotated Image')
    plt.axis("off")

    plt.subplot(344), plt.imshow(imgs_mask_train[2236, :, :, 1], 'gray'), plt.title('Rotated Mask')
    plt.axis("off")

    plt.subplot(345), plt.imshow(imgs_train[2237], 'gray'), plt.title('Flipped Image')
    plt.axis("off")

    plt.subplot(346), plt.imshow(imgs_mask_train[2237, :, :, 2], 'gray'), plt.title('Flipped Mask')
    plt.axis("off")

    # plt.subplot(347), plt.imshow(newimgFlipV[135], 'gray'), plt.title('Flipped V Image')
    # plt.axis("off")
    #
    # plt.subplot(348), plt.imshow(newmaskFlipV[135], 'gray'), plt.title('Flipped V Mask')
    # plt.axis("off")
    #
    # plt.subplot(349), plt.imshow(newimgBlur[135], 'gray'), plt.title('Blur Image')
    # plt.axis("off")
    #
    # plt.subplot(3,4,10), plt.imshow(newmaskBlur[135], 'gray'), plt.title('Blur Mask')
    # plt.axis("off")

    fig.show()

    print("New dataset size :" + str(imgs_train.shape))

    return imgs_train, imgs_mask_train

