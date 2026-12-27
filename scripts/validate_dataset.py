import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/fivek_pilot"

SPLIT_COUNTS = {
    "development": 20,
    "calibration": 200,
    "test": 300,
}

VARIANTS = {
    "neutral": {None},
    "contrast_curve": {0.6, 0.8, 1.2, 1.4},
    "saturation": {0.6, 0.8, 1.2, 1.4},
    "sharpness": {0.25, 0.5, 1.0, 1.5},
}

REQUIRED_COLUMNS = {
    "photo_id",
    "split",
    "operation",
    "factor",
    "clipping_fraction",
    "width",
    "height",
    "file_path",
}


def validate_splits() -> list[str]:
    errors = []
    split_ids = {}

    for split, expected_count in SPLIT_COUNTS.items():
        raw_dir = DATA_DIR / "raw" / split
        photo_ids = {path.stem for path in raw_dir.glob("*.dng")}

        split_ids[split] = photo_ids

        if len(photo_ids) != expected_count:
            errors.append(
                f"{split}: expected {expected_count} RAW images, found {len(photo_ids)}"
            )

    for first, second in combinations(split_ids, 2):
        overlap = split_ids[first] & split_ids[second]

        if overlap:
            errors.append(f"Overlap between {first} and {second}: {sorted(overlap)}")

    return errors


def validate_dataset(split: str) -> None:
    errors = validate_splits()

    metadata_path = DATA_DIR / "metadata" / f"processed_{split}.csv"
    raw_dir = DATA_DIR / "raw" / split
    processed_dir = DATA_DIR / "processed" / split

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    df = pd.read_csv(metadata_path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    expected_photos = SPLIT_COUNTS[split]

    expected_variants = {"neutral": {None}} if split == "calibration" else VARIANTS

    expected_keys = {
        (operation, factor)
        for operation, factors in expected_variants.items()
        for factor in factors
    }

    variants_per_photo = len(expected_keys)
    expected_rows = expected_photos * variants_per_photo

    raw_ids = {path.stem for path in raw_dir.glob("*.dng")}
    metadata_ids = set(df["photo_id"])

    # Проверка количества записей
    if len(df) != expected_rows:
        errors.append(f"Expected {expected_rows} rows, found {len(df)}")

    if df["photo_id"].nunique() != expected_photos:
        errors.append("Incorrect number of unique photo IDs")

    # Проверка соответствия исходным RAW
    if raw_ids != metadata_ids:
        errors.append("RAW and metadata photo IDs do not match")

    # Проверка split
    if not df["split"].eq(split).all():
        errors.append("Incorrect split values")

    # Проверка дубликатов
    if df.duplicated(["photo_id", "operation", "factor"]).any():
        errors.append("Duplicate image variants found")

    if df["file_path"].duplicated().any():
        errors.append("Duplicate file paths found")

    # Проверка clipping_fraction
    if not df["clipping_fraction"].between(0, 1).all():
        errors.append("Invalid clipping_fraction values")

    # Проверка набора версий каждой фотографии
    for photo_id, group in df.groupby("photo_id"):
        actual_keys = {
            (
                row.operation,
                None if pd.isna(row.factor) else row.factor,
            )
            for row in group.itertuples(index=False)
        }

        if actual_keys != expected_keys:
            errors.append(f"{photo_id}: incorrect image variants")

        if len(group) != variants_per_photo:
            errors.append(f"{photo_id}: incorrect variant count")

    # Проверка файлов изображений
    metadata_files = set()

    for row in df.itertuples(index=False):
        path = (ROOT / row.file_path).resolve()
        metadata_files.add(path)

        filename = (
            "neutral.png"
            if row.operation == "neutral"
            else f"{row.operation}_{row.factor:.2f}.png"
        )

        expected_path = (processed_dir / row.photo_id / filename).resolve()

        if path != expected_path:
            errors.append(f"Unexpected file path: {path}")

        if not path.is_file():
            errors.append(f"Missing file: {path}")
            continue

        try:
            with Image.open(path) as image:
                if image.format != "PNG":
                    errors.append(f"Incorrect format: {path}")

                if image.mode != "RGB":
                    errors.append(f"Incorrect color mode: {path}")

                if image.size != (row.width, row.height):
                    errors.append(f"Incorrect dimensions: {path}")

                if max(image.size) > 1024:
                    errors.append(f"Image exceeds 1024 pixels: {path}")

                image.verify()

        except Exception as error:  # noqa: BLE001
            errors.append(f"Invalid image {path}: {error}")

    # Проверка лишних файлов
    actual_files = {path.resolve() for path in processed_dir.rglob("*.png")}

    extra_files = actual_files - metadata_files

    if extra_files:
        errors.append(f"Found {len(extra_files)} extra PNG files")

    # Вывод результатов
    print(f"\nSplit: {split}")
    print(f"Expected images: {expected_rows}")
    print(f"Actual images: {len(df)}")
    print(f"Unique photo IDs: {df['photo_id'].nunique()}")

    print("\nOperation counts:")
    print(df["operation"].value_counts())

    if errors:
        print(f"\n[FAIL] Found {len(errors)} errors:")

        for error in errors:
            print(f" - {error}")

        raise SystemExit(1)

    print("\n[OK] Dataset validation passed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=list(SPLIT_COUNTS),
        default="development",
    )

    args = parser.parse_args()

    validate_dataset(args.split)
