import numpy as np


def clipping_fraction(image: np.ndarray) -> float:
    mask = (image > 1) | (image < 0)
    res = np.any(mask, axis=-1)
    return float(np.mean(res))


def rms_contrast(image: np.ndarray) -> float:
    image = np.clip(image, 0.0, 1.0)
    luma = 0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]

    return float(np.std(luma))
