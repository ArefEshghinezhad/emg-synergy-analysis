"""Create two entirely synthetic Pre/Post pairs for a local smoke test."""

import argparse
from pathlib import Path

import numpy as np
from openpyxl import Workbook


def create_demo(root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(55)
    centers = np.array([0.18, 0.18, 0.42, 0.42, 0.62, 0.62, 0.8, 0.8])
    for runner in ("Demo01", "Demo02"):
        folder = root / runner
        folder.mkdir()
        for visit in ("Pre", "Post"):
            workbook = Workbook(write_only=True)
            for number, length in enumerate((1380, 1410, 1440), start=1):
                sheet = workbook.create_sheet(f"Cycle{number}")
                sheet.append([f"m{i}" for i in range(1, 9)])
                phase = np.linspace(0.0, 1.0, length)[:, None]
                envelope = 0.07 + np.exp(-(((phase - centers) / 0.11) ** 2))
                samples = rng.normal(size=(length, 8)) * envelope
                for row in samples.tolist():
                    sheet.append(row)
            workbook.save(folder / f"{visit}.xlsx")
    print("Created two synthetic pairs for testing. Never pool them with study data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A new directory outside your study data")
    args = parser.parse_args()
    try:
        create_demo(args.directory)
    except FileExistsError:
        parser.error("This location already exists. Choose a new directory.")
