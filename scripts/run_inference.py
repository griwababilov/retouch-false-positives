from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.detectors.univfd import load_univfd, predict_univfd


def run_inference(
    metadata_path: Path,
    output_path: Path,
) -> None:

    df = pd.read_csv(metadata_path)

    model = load_univfd(device=torch.device("cuda"))

    print("model successfully loaded!")

    records = []

    start = perf_counter()

    for row in tqdm(df.itertuples(index=False), total=len(df)):
        with Image.open(row.file_path) as image:
            logit, score = predict_univfd(model, image)

            records.append([*row, "univfd", logit, score])

    elapsed = perf_counter() - start

    print(f"Total time: {elapsed:.2f} s")
    print(f"Time per image: {elapsed / len(df):.4f} s")
    print(f"Images per second: {len(df) / elapsed:.2f}")

    univfd_df = pd.DataFrame(
        records,
        columns=[*df.columns, "detector", "logit", "score"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    univfd_df.to_csv(output_path, index=False)

    print(univfd_df.shape)
    print(univfd_df.head())
    print(f"Results saved to: {output_path.resolve()}")


if __name__ == "__main__":
    CSV_PATH = Path("data/fivek_pilot/metadata/processed_test.csv")
    OUTPUT_PATH = Path("results/univfd/test_scores.csv")

    run_inference(CSV_PATH, OUTPUT_PATH)
