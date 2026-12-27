from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import clipping_fraction
from src.raw_io import read_dng, resize_image, save_image
from src.retouch import (
    adjust_contrast_curve,
    adjust_saturation,
    adjust_sharpness,
)

CONTRAST_FACTORS = [0.6, 0.8, 1.2, 1.4]
SATURATION_FACTORS = [0.6, 0.8, 1.2, 1.4]
SHARPNESS_FACTORS = [0.25, 0.5, 1.0, 1.5]

OPERATIONS = {
    # "contrast": (adjust_contrast, CONTRAST_FACTORS),
    "contrast_curve": (adjust_contrast_curve, CONTRAST_FACTORS),
    "saturation": (adjust_saturation, SATURATION_FACTORS),
    "sharpness": (adjust_sharpness, SHARPNESS_FACTORS),
}

src = Path("data/fivek_pilot/raw/test")
dist = Path("data/fivek_pilot/processed/test")


def append_record(
    records: list[dict],
    image: np.ndarray,
    photo_id: str,
    split: str,
    operation: str,
    factor: float | None,
    clipping: float,
    file_path: Path,
) -> None:

    records.append(
        {
            "photo_id": photo_id,
            "split": split,
            "operation": operation,
            "factor": factor,
            "clipping_fraction": clipping,
            "width": image.shape[1],
            "height": image.shape[0],
            "file_path": file_path.as_posix(),
        }
    )


def prepare_dataset(
    input_path: Path, output_dir: Path, neutral_only: bool = False
) -> None:

    records = []
    split = input_path.name

    paths = sorted(input_path.glob("*.dng"))
    total = len(paths)

    for i, path in enumerate(paths):
        img_name = path.stem
        frame_dir = output_dir / img_name
        frame_dir.mkdir(parents=True, exist_ok=True)

        image = read_dng(path)
        image = resize_image(image)

        file_path = frame_dir / "neutral.png"
        clipping = clipping_fraction(image)

        save_image(image, file_path)

        append_record(
            records,
            image,
            img_name,
            split,
            "neutral",
            None,
            clipping,
            file_path,
        )

        if not neutral_only:
            for operation, (func, factors) in OPERATIONS.items():
                for factor in factors:
                    processed = func(image, factor)

                    file_path = frame_dir / f"{operation}_{factor:.2f}.png"
                    clipping = clipping_fraction(processed)

                    save_image(processed, file_path)

                    append_record(
                        records,
                        processed,
                        img_name,
                        split,
                        operation,
                        factor,
                        clipping,
                        file_path,
                    )

        print(f"[{i}/{total}] {img_name} done. {total - i} left.")

    # Сохранение метаданных
    metadata_dir = Path("data/fivek_pilot/metadata")
    metadata_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(metadata_dir / f"processed_{split}.csv", index=False)

    print(df.shape)
    print(df.head())
    print(df["operation"].value_counts())


if __name__ == "__main__":
    prepare_dataset(src, dist, neutral_only=False)
