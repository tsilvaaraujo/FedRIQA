# encoding: utf-8
"""EyeQ data access for RIQA.

Design decisions (see project plan):

- **Official splits only.** ``load_split`` reads exactly one EyeQ label CSV
  (e.g. ``Label_EyeQ_train.filtered.csv``) against one image directory. It does
  NOT merge train+test nor re-stratify — the patient-stratified re-division used
  elsewhere changes the original class distribution and breaks comparability
  with the EyeQ/MCF-Net literature.
- **Federated partitioning is IID and non-destructive.** ``iid_partition``
  returns a disjoint, deterministic set of row indices per client; the official
  distribution is preserved in aggregate.

The three colour-space views (RGB/HSV/LAB) and the one-hot quality label are
produced exactly as in ``EyeQ/MCF_Net/dataloader/EyeQ_loader.py``.
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageCms
from sklearn import preprocessing
from torch.utils.data import Dataset

IMAGE_COLUMN = "image"
LABEL_COLUMN = "quality"


def _resolve_png(image_dir: str, csv_image_name: str) -> str:
    """Map a CSV image name (e.g. ``10009_left.jpeg``) to its preprocessed PNG."""
    stem = os.path.splitext(str(csv_image_name))[0]
    return os.path.join(image_dir, stem + ".png")


def read_label_rows(csv_path: str, image_dir: str, n_class: int = 3):
    """Return (image_paths, one_hot_labels, csv_names) for images that exist.

    Mirrors ``load_eyeQ_excel``: skips rows whose PNG is missing so a partially
    preprocessed dataset still loads.
    """
    binarizer = preprocessing.LabelBinarizer()
    binarizer.fit(np.array(range(n_class)))

    frame = pd.read_csv(csv_path)
    image_paths, labels, csv_names, skipped = [], [], [], []

    for idx in range(len(frame)):
        csv_name = frame[IMAGE_COLUMN][idx]
        png_path = _resolve_png(image_dir, csv_name)
        if not os.path.exists(png_path):
            skipped.append(png_path)
            continue
        image_paths.append(png_path)
        csv_names.append(csv_name)
        labels.append(binarizer.transform([int(frame[LABEL_COLUMN][idx])]))

    if skipped:
        print(f"Warning: skipped {len(skipped)} missing images from {csv_path}")
        for path in skipped[:5]:
            print(f"  - {path}")
        if len(skipped) > 5:
            print(f"  ... and {len(skipped) - 5} more")

    return image_paths, labels, csv_names


class MCFDataset(Dataset):
    """Returns (RGB, HSV, LAB) float tensors and the one-hot quality label.

    ``transform1`` is applied to the PIL image before the colour-space split;
    ``transform2`` to each resulting array.
    """

    def __init__(self, image_paths, labels, csv_names, transform1=None, transform2=None, n_class=3):
        self.image_names = image_paths
        self.labels = labels
        self.csv_image_names = csv_names
        self.n_class = n_class
        self.transform1 = transform1
        self.transform2 = transform2
        self.rgb2lab_transform = self._build_lab_transform()

    @staticmethod
    def _build_lab_transform():
        srgb_profile = ImageCms.createProfile("sRGB")
        lab_profile = ImageCms.createProfile("LAB")
        return ImageCms.buildTransformFromOpenProfiles(srgb_profile, lab_profile, "RGB", "LAB")

    def __getstate__(self):
        # the ImageCms transform is a C object that does not pickle; drop it and
        # rebuild on unpickling, so the dataset survives being sent to DDP workers
        # (torch.multiprocessing "spawn") and DataLoader workers.
        state = self.__dict__.copy()
        state["rgb2lab_transform"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.rgb2lab_transform is None:
            self.rgb2lab_transform = self._build_lab_transform()

    def __getitem__(self, index):
        image = Image.open(self.image_names[index]).convert("RGB")

        if self.transform1 is not None:
            image = self.transform1(image)

        img_hsv = image.convert("HSV")
        img_lab = ImageCms.applyTransform(image, self.rgb2lab_transform)

        img_rgb = np.asarray(image).astype("float32")
        img_hsv = np.asarray(img_hsv).astype("float32")
        img_lab = np.asarray(img_lab).astype("float32")

        if self.transform2 is not None:
            img_rgb = self.transform2(img_rgb)
            img_hsv = self.transform2(img_hsv)
            img_lab = self.transform2(img_lab)

        label = self.labels[index]
        return (
            torch.FloatTensor(img_rgb),
            torch.FloatTensor(img_hsv),
            torch.FloatTensor(img_lab),
            torch.FloatTensor(label).squeeze(),
        )

    def __len__(self):
        return len(self.image_names)


def load_split(csv_path: str, image_dir: str, transform1=None, transform2=None, n_class=3) -> MCFDataset:
    """Build an ``MCFDataset`` from one official EyeQ split (no re-division)."""
    image_paths, labels, csv_names = read_label_rows(csv_path, image_dir, n_class=n_class)
    return MCFDataset(image_paths, labels, csv_names, transform1, transform2, n_class)


def iid_partition(num_rows: int, num_partitions: int, partition_id: int, seed: int = 0) -> np.ndarray:
    """Disjoint, deterministic IID row indices for ``partition_id`` of ``num_partitions``.

    A fixed-seed permutation is split into near-equal contiguous blocks, so the
    partitions are stable across clients/processes and cover every row exactly
    once (the official class distribution is preserved in aggregate).
    """
    if num_partitions < 1:
        raise ValueError("num_partitions must be >= 1")
    if not 0 <= partition_id < num_partitions:
        raise ValueError("partition_id out of range")
    order = np.random.default_rng(seed).permutation(num_rows)
    return np.array_split(order, num_partitions)[partition_id]
