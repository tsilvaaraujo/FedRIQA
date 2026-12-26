"""Tests for the offline fundus preprocessing (riqa.preprocess).

``filter_csv`` needs only pandas and runs everywhere. The image round-trip needs
OpenCV, so it is skipped when ``cv2`` is unavailable (e.g. the local dev venv);
it exercises the real path on the cluster/container where the ``preprocess``
extra is installed.
"""
import os

import numpy as np
import pandas as pd
import pytest

from riqa.preprocess import filter_csv, list_images, process_split


def test_filter_csv_keeps_only_present_images(tmp_path):
    images = tmp_path / "proc"
    images.mkdir()
    (images / "a.png").write_bytes(b"\x89PNG")  # present
    # "b" has no processed PNG -> must be dropped

    csv_in = tmp_path / "labels.csv"
    pd.DataFrame(
        {"image": ["a.jpeg", "b.jpeg"], "quality": [0, 1], "DR_grade": [0, 2]}
    ).to_csv(csv_in, index=False)

    out = tmp_path / "labels.filtered.csv"
    stats = filter_csv(str(csv_in), str(images), str(out))

    assert stats == {"input": 2, "kept": 1, "missing": 1}
    df = pd.read_csv(out)
    assert list(df["image"]) == ["a.jpeg"]
    # columns are preserved
    assert list(df.columns) == ["image", "quality", "DR_grade"]


def test_process_split_crops_and_resizes(tmp_path):
    cv2 = pytest.importorskip("cv2")

    raw = tmp_path / "raw"
    raw.mkdir()
    proc = tmp_path / "proc"

    # synthetic fundus: bright filled disc on a black background
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    cv2.circle(img, (400, 300), 250, (180, 120, 90), thickness=-1)
    cv2.imwrite(str(raw / "img1.jpeg"), img)

    stats = process_split(str(raw), str(proc), pattern="*.jpeg", size=256, workers=1)

    assert stats["found"] == 1
    assert stats["success"] == 1
    assert not stats["failures"]

    out = proc / "img1.png"
    assert out.exists()
    read = cv2.imread(str(out))
    assert read is not None
    assert read.shape == (256, 256, 3)


def test_list_images_recursive_finds_nested(tmp_path):
    raw = tmp_path / "raw"
    (raw / "p1").mkdir(parents=True)
    (raw / "p2").mkdir(parents=True)
    (raw / "top.jpg").write_bytes(b"x")
    (raw / "p1" / "1_l1.jpg").write_bytes(b"x")
    (raw / "p2" / "2_r1.jpg").write_bytes(b"x")

    assert len(list_images(str(raw), "*.jpg")) == 1
    found = list_images(str(raw), "*.jpg", recursive=True)
    assert len(found) == 3
    assert [os.path.basename(p) for p in found] == ["1_l1.jpg", "2_r1.jpg", "top.jpg"]


def test_process_split_skips_existing(tmp_path):
    cv2 = pytest.importorskip("cv2")

    raw = tmp_path / "raw"
    raw.mkdir()
    proc = tmp_path / "proc"
    proc.mkdir()

    img = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(img, (200, 200), 150, (200, 150, 120), thickness=-1)
    cv2.imwrite(str(raw / "img1.jpeg"), img)

    first = process_split(str(raw), str(proc), pattern="*.jpeg", size=128, workers=1)
    assert first["success"] == 1

    # second run: the PNG already exists -> skipped, not reprocessed
    second = process_split(str(raw), str(proc), pattern="*.jpeg", size=128, workers=1)
    assert second["success"] == 0
    assert not second["failures"]
