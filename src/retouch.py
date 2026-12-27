import cv2
import numpy as np

# from raw_io import read_dng


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    return 0.5 + factor * (image - 0.5)


def adjust_contrast_curve(image: np.ndarray, factor: float) -> np.ndarray:
    return image + 2 * (factor - 1) * image * (1 - image) * (2 * image - 1)


def adjust_saturation(image: np.ndarray, factor: float) -> np.ndarray:  # насыщенность
    R, G, B = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    luma = 0.2126 * R + 0.7152 * G + 0.0722 * B
    luma = luma[:, :, np.newaxis]
    return luma + factor * (image - luma)


def adjust_sharpness(
    image: np.ndarray, factor: float
) -> np.ndarray:  # резкость (выраженность границ)
    blur = cv2.GaussianBlur(
        image, ksize=(9, 9), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT
    )
    return image + factor * (image - blur)


# img = read_dng("data\\fivek_pilot\\raw\\development\\a0205.dng")
# print(adjust_saturation(img, 0.5))
# print(adjust_saturation(img, 0.5).shape)
