import numpy as np

from riqa import transforms as T
from riqa.data import iid_partition, load_split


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
