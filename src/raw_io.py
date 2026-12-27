from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rawpy import ColorSpace, Params, imread


def read_dng(path: str | Path) -> np.ndarray:

    params = Params(
        output_bps=16,
        use_camera_wb=True,
        use_auto_wb=False,
        no_auto_bright=True,
        bright=1.0,
        output_color=ColorSpace.sRGB,
        gamma=(2.4, 12.92),
    )

    with imread(str(path)) as raw:
        rgb_array = raw.postprocess(params=params)

        return rgb_array.astype(np.float32) / np.iinfo(rgb_array.dtype).max


def resize_image(image: np.ndarray, long_edge: int = 1024) -> np.ndarray:
    height, width = image.shape[:2]
    k = long_edge / max(width, height)

    if k >= 1:
        return image

    resized = cv2.resize(
        image,
        (round(width * k), round(height * k)),
        interpolation=cv2.INTER_AREA,
    )

    return np.clip(resized, 0.0, 1.0)


def save_image(image: np.ndarray, path: str | Path) -> None:
    image = np.clip(image, 0, 1) * np.iinfo(np.uint8).max
    image = np.round(image).astype(np.uint8)
    Image.fromarray(image).save(str(path))


if __name__ == "__main__":
    ...
