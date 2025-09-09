import albumentations as A
import numpy as np


def augmentation_albumentations(images, masks, img_rows, img_cols):
    aug = A.Compose([
        A.HorizontalFlip(),
        A.VerticalFlip(),
        A.Rotate(limit=20),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2)
    ])

    augmented_images = []
    augmented_masks = []

    for img, mask in zip(images, masks):
        augmented = aug(image=img, mask=mask)
        augmented_images.append(augmented['image'])
        augmented_masks.append(augmented['mask'])

    return np.array(augmented_images), np.array(augmented_masks)