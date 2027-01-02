import os

import numpy as np

from riqa import transforms as T
from riqa.data import iid_partition, load_split, patient_split, train_val_split


def test_load_split_shapes(cfg):
    ds = load_split(
        cfg.train_csv, cfg.train_images_dir,
        transform1=T.eval_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=3,
    )
    assert len(ds) == 12
    rgb, hsv, lab, label = ds[0]
    assert rgb.shape == (3, cfg.crop_size, cfg.crop_size)
    assert hsv.shape == rgb.shape and lab.shape == rgb.shape
    assert label.shape == (3,)
    assert float(label.sum()) == 1.0  # one-hot


def test_iid_partition_disjoint_and_complete():
    n, k = 12, 3
    parts = [iid_partition(n, k, pid, seed=0) for pid in range(k)]
    sizes = [len(p) for p in parts]
    assert sum(sizes) == n
    assert max(sizes) - min(sizes) <= 1  # balanced
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(n))  # covers every row once
    # deterministic
    assert np.array_equal(parts[0], iid_partition(n, k, 0, seed=0))


def test_train_val_split_disjoint_complete_and_deterministic():
    tr, va = train_val_split(20, val_frac=0.25, seed=0)
    assert len(va) == 5 and len(tr) == 15
    assert sorted(tr.tolist() + va.tolist()) == list(range(20))  # covers every row once
    assert set(tr).isdisjoint(set(va))
    tr2, va2 = train_val_split(20, val_frac=0.25, seed=0)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)  # deterministic


def test_train_val_split_stratified_keeps_each_class():
    labels = [0] * 10 + [1] * 10 + [2] * 4
    tr, va = train_val_split(len(labels), val_frac=0.1, seed=0, stratify=labels)
    labels = np.asarray(labels)
    # every class contributes at least one validation row (round(4 * .1) == 0 -> forced 1)
    assert set(labels[va]) == {0, 1, 2}
    assert set(tr).isdisjoint(set(va))


def test_train_val_split_zero_frac_holds_nothing_out():
    tr, va = train_val_split(8, val_frac=0.0, seed=0)
    assert len(va) == 0 and len(tr) == 8


def test_patient_split_keeps_every_patient_on_one_side():
    eyes = [f"img/{p}_{side}.png" for p in range(40) for side in ("left", "right")]
    visits = [f"img/{p}_{view}.png" for p in range(100, 120) for view in ("l1", "l2", "r1", "r2")]
    names = eyes + visits
    quality = [i % 3 for i in range(len(names))]
    tr, va = patient_split(names, val_frac=0.2, seed=0, stratify=quality)

    def patients(rows):
        return {os.path.basename(names[i]).split("_")[0] for i in rows}

    assert sorted(tr.tolist() + va.tolist()) == list(range(len(names)))
    assert len(patients(va)) == 12 and patients(tr).isdisjoint(patients(va))


def test_patient_split_without_identities_is_the_image_split():
    names = [f"Local1-{i}.png" for i in range(30)]
    for got, expected in zip(patient_split(names, 0.2, seed=3), train_val_split(30, 0.2, seed=3)):
        assert np.array_equal(got, expected)
