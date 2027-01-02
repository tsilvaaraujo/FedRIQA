"""Multi-dataset attribute loaders: harmonisation, row readers, AttributeDataset."""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from riqa import taxonomy as tax
from riqa.data import AttributeDataset, deepdrid_rows, mshf_rows


def _png(path, seed=0, size=16):
    arr = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)


# --------------------------------------------------------------------------- #
# harmonisation convention (1 = problem)
# --------------------------------------------------------------------------- #
def test_to_problem_deepdrid_is_ordinal():
    assert tax.to_problem("DeepDRiD", "artifact", 6) == 1
    assert tax.to_problem("DeepDRiD", "artifact", 4) == 0
    assert tax.to_problem("DeepDRiD", "clarity", 4) == 1
    assert tax.to_problem("DeepDRiD", "clarity", 6) == 0


def test_to_problem_mshf_is_inverted():
    # MSHF ships 1 = good -> inverted to 1 = problem
    assert tax.to_problem("MSHF", "illumination", 1) == 0
    assert tax.to_problem("MSHF", "illumination", 0) == 1
    assert "MSHF" in tax.GOOD_IS_ONE


# --------------------------------------------------------------------------- #
# DeepDRiD reader
# --------------------------------------------------------------------------- #
def test_deepdrid_rows_binarise_and_skip_missing(tmp_path):
    img = tmp_path / "img"
    img.mkdir()
    _png(img / "ok.png", seed=1)
    _png(img / "bad.png", seed=2)
    frame = pd.DataFrame([
        {"image_id": "ok", "Clarity": 10, "Field definition": 8, "Artifact": 0},
        {"image_id": "bad", "Clarity": 4, "Field definition": 4, "Artifact": 6},
        {"image_id": "gone", "Clarity": 10, "Field definition": 8, "Artifact": 0},  # no PNG
    ])
    paths, targets, *_ = deepdrid_rows(frame, str(img))
    assert len(paths) == 2  # 'gone' skipped
    assert targets[0] == {"artifact": 0, "clarity": 0, "field": 0}
    assert targets[1] == {"artifact": 1, "clarity": 1, "field": 1}


# --------------------------------------------------------------------------- #
# MSHF reader
# --------------------------------------------------------------------------- #
def test_mshf_rows_invert_and_skip_sheets_and_empty_names(tmp_path):
    img = tmp_path / "img"
    img.mkdir()
    _png(img / "a.png", seed=1)
    _png(img / "b.png", seed=2)
    frames = {
        "UWF": pd.DataFrame([
            {"image name": "a", "illumination": 1, "clarity": 1, "contrast": 1, "Overall": 1},
            {"image name": "b", "illumination": 0, "clarity": 0, "contrast": 0, "Overall": 0},
            {"image name": "", "illumination": 1, "clarity": 1, "contrast": 1, "Overall": 1},  # empty name
        ]),
        "DR-ZJU": pd.DataFrame([{"image name": "z", "gold standard": 1}]),  # no attr columns -> skipped
    }
    paths, targets, _ = mshf_rows(frames, str(img))
    assert len(paths) == 2
    assert targets[0] == {"illumination": 0, "contrast": 0, "clarity": 0}  # good -> ok
    assert targets[1] == {"illumination": 1, "contrast": 1, "clarity": 1}  # bad -> problem


# --------------------------------------------------------------------------- #
# AttributeDataset
# --------------------------------------------------------------------------- #
def test_attribute_dataset_item_shape_and_mask(tmp_path):
    p = tmp_path / "x.png"
    _png(p, seed=3)
    ds = AttributeDataset(
        image_paths=[str(p)],
        attr_targets=[{"artifact": 1, "clarity": 0, "field": 1}],
        dataset="DeepDRiD",
    )
    item = ds[0]
    assert item["attr"].shape == (6,)
    assert item["attr_mask"].shape == (6,)
    # canonical order: focus, illumination, contrast, clarity, field, artifact
    assert item["attr_mask"].tolist() == [0, 0, 0, 1, 1, 1]
    assert item["attr"].tolist() == [0, 0, 0, 0, 1, 1]  # clarity ok, field+artifact problem
    assert float(item["general_valid"]) == 0.0          # attribute-only client
    assert item["general"].shape == (3,)


def test_attribute_dataset_collates_in_a_dataloader(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        _png(p, seed=i)
        paths.append(str(p))
    ds = AttributeDataset(
        image_paths=paths,
        attr_targets=[{"illumination": 0, "contrast": 1, "clarity": 0}] * 4,
        dataset="MSHF",
    )
    batch = next(iter(DataLoader(ds, batch_size=2, num_workers=0)))
    assert batch["attr"].shape == (2, 6)
    assert batch["attr_mask"].shape == (2, 6)
    assert batch["general"].shape == (2, 3)
    assert batch["rgb"].shape[0] == 2


def test_overall_verdict_keeps_adequate_polarity_and_marks_missing(tmp_path):
    for name in ("a", "b"):
        _png(tmp_path / f"{name}.png")
    scores = {"Clarity": 10, "Field definition": 8, "Artifact": 0}
    deepdrid = pd.DataFrame([{"image_id": "a", **scores, "Overall quality": 1},
                             {"image_id": "b", **scores, "Overall quality": 0}])
    assert deepdrid_rows(deepdrid, str(tmp_path))[2] == [1.0, 0.0]
    mshf = pd.DataFrame([{"image name": "a", "illumination": 1, "contrast": 1, "clarity": 1, "Overall": 1},
                         {"image name": "b", "illumination": 0, "contrast": 0, "clarity": 1, "Overall": 0}])
    assert mshf_rows({"s": mshf}, str(tmp_path))[2] == [1.0, 0.0]

    unrated = deepdrid_rows(deepdrid.drop(columns="Overall quality"), str(tmp_path))[2]
    assert np.isnan(unrated).all()


def test_mild_problems_are_flagged_apart_from_severe_ones(tmp_path):
    for name in ("clean", "mild", "severe"):
        _png(tmp_path / f"{name}.png")
    frame = pd.DataFrame([
        {"image_id": "clean", "Clarity": 8, "Field definition": 8, "Artifact": 0},
        {"image_id": "mild", "Clarity": 6, "Field definition": 6, "Artifact": 1},
        {"image_id": "severe", "Clarity": 4, "Field definition": 4, "Artifact": 6},
    ])
    paths, severe, _, mild = deepdrid_rows(frame, str(tmp_path))
    ds = AttributeDataset(paths, severe, "DeepDRiD", mild_targets=mild)
    assert [int(ds[i]["attr"].sum()) for i in range(3)] == [0, 0, 3]
    assert [int(ds[i]["attr_mild"].sum()) for i in range(3)] == [0, 3, 3]
    assert tax.to_mild_problem("MSHF", "clarity", 0) == 1
