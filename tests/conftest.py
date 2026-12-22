"""Synthetic EyeQ-shaped fixture: a few generated fundus PNGs + minimal CSVs.

Lets the whole pipeline run on CPU without the real dataset. Images are tiny and
training uses ``crop_size=64`` / ``num_workers=0`` (the latter avoids Windows
DataLoader spawn issues under pytest).
"""
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from riqa.config import RiqaConfig

CROP = 64


def _write_split(img_dir: str, csv_path: str, per_class: int, seed: int) -> None:
    os.makedirs(img_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    idx = 0
    for quality in (0, 1, 2):
        for _ in range(per_class):
            stem = f"{seed:02d}{idx:04d}_left"
            arr = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
            Image.fromarray(arr, "RGB").save(os.path.join(img_dir, stem + ".png"))
            rows.append({"image": stem + ".jpeg", "quality": quality, "DR_grade": 0})
            idx += 1
    pd.DataFrame(rows).to_csv(csv_path, index=True)  # index col mirrors the real CSVs


@pytest.fixture
def eyeq_dir(tmp_path):
    base = tmp_path / "eyeq"
    train_dir = base / "train"
    test_dir = base / "test"
    train_csv = base / "Label_EyeQ_train.filtered.csv"
    test_csv = base / "Label_EyeQ_test.filtered.csv"
    _write_split(str(train_dir), str(train_csv), per_class=4, seed=1)   # 12 train
    _write_split(str(test_dir), str(test_csv), per_class=3, seed=2)     # 9 test
    return {
        "train_csv": str(train_csv),
        "train_images_dir": str(train_dir),
        "test_csv": str(test_csv),
        "test_images_dir": str(test_dir),
    }


@pytest.fixture
def cfg(eyeq_dir) -> RiqaConfig:
    return RiqaConfig(
        pretrained=False,
        batch_size=2,
        crop_size=CROP,
        num_workers=0,
        local_epochs=1,
        seed=0,
        train_csv=eyeq_dir["train_csv"],
        train_images_dir=eyeq_dir["train_images_dir"],
        test_csv=eyeq_dir["test_csv"],
        test_images_dir=eyeq_dir["test_images_dir"],
    )
