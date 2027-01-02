"""Dataset access for RIQA.

``load_split`` reads one official EyeQ label CSV against one image directory,
with no train/test merge or re-stratification (that would alter the class
distribution and break comparability with the EyeQ/MCF-Net literature);
``iid_partition`` shards it disjointly and deterministically per client. The
RGB/HSV/LAB views follow ``EyeQ/MCF_Net/dataloader/EyeQ_loader.py``.

EyeQ feeds the general Good/Usable/Reject head (:class:`MCFDataset`); the other
datasets annotate per-attribute quality (:class:`AttributeDataset`), harmonised
to the canonical attributes and the ``1 = problem`` convention via
:mod:`riqa.taxonomy`.
"""
import os
import re

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageCms
from sklearn import preprocessing
from torch.utils.data import Dataset

from . import taxonomy as tax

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

    _report_skipped(skipped, csv_path)
    return image_paths, labels, csv_names


def _report_skipped(skipped, source):
    if not skipped:
        return
    print(f"Warning: skipped {len(skipped)} missing images from {source}")
    for path in skipped[:5]:
        print(f"  - {path}")
    if len(skipped) > 5:
        print(f"  ... and {len(skipped) - 5} more")


class _ColourSpaceDataset(Dataset):
    """Base: load an image as the three colour-space views and stay picklable."""

    def __init__(self, transform1=None, transform2=None):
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
        # rebuild on unpickling so the dataset survives being sent to worker procs.
        state = self.__dict__.copy()
        state["rgb2lab_transform"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.rgb2lab_transform is None:
            self.rgb2lab_transform = self._build_lab_transform()

    def _views(self, path):
        image = Image.open(path).convert("RGB")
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

        return torch.FloatTensor(img_rgb), torch.FloatTensor(img_hsv), torch.FloatTensor(img_lab)


class MCFDataset(_ColourSpaceDataset):
    """Returns (RGB, HSV, LAB) float tensors and the one-hot quality label."""

    def __init__(self, image_paths, labels, csv_names, transform1=None, transform2=None, n_class=3):
        super().__init__(transform1, transform2)
        self.image_names = image_paths
        self.labels = labels
        self.csv_image_names = csv_names
        self.n_class = n_class

    def __getitem__(self, index):
        rgb, hsv, lab = self._views(self.image_names[index])
        label = self.labels[index]
        return rgb, hsv, lab, torch.FloatTensor(label).squeeze()

    def __len__(self):
        return len(self.image_names)


def load_split(csv_path: str, image_dir: str, transform1=None, transform2=None, n_class=3) -> MCFDataset:
    """Build an ``MCFDataset`` from one official EyeQ split (no re-division)."""
    image_paths, labels, csv_names = read_label_rows(csv_path, image_dir, n_class=n_class)
    return MCFDataset(image_paths, labels, csv_names, transform1, transform2, n_class)


class AttributeDataset(_ColourSpaceDataset):
    """Per-attribute quality dataset for the attribute heads.

    Each item is a dict with the three colour-space views plus, in the canonical
    :data:`riqa.taxonomy.ATTRIBUTES` order, the problem flags (``attr``, ``1 =
    problem``) and a presence mask (``attr_mask``, ``1`` where this dataset
    annotates the attribute); ``attr_mild`` also flags the mild problems of a graded
    dataset. ``general``/``general_valid`` carry the optional
    Good/Usable/Reject label; these datasets annotate attributes only, so
    ``general_valid`` is 0 and the general head is skipped for them. ``overall`` is
    the dataset's own binary quality verdict (``1 = adequate``, NaN when absent).
    """

    def __init__(self, image_paths, attr_targets, dataset, general_labels=None,
                 transform1=None, transform2=None, n_class=3, overall=None,
                 mild_targets=None):
        super().__init__(transform1, transform2)
        self.image_names = image_paths
        self.attr_targets = attr_targets
        self.mild_targets = attr_targets if mild_targets is None else mild_targets
        self.dataset = dataset
        self.general_labels = general_labels
        self.overall = overall
        self.n_class = n_class
        present = set(tax.attributes_for(dataset))
        self.attr_mask = torch.tensor([1.0 if a in present else 0.0 for a in tax.ATTRIBUTES])

    @staticmethod
    def _flags(targets):
        flags = torch.zeros(len(tax.ATTRIBUTES))
        for name, value in targets.items():
            flags[tax.attribute_index(name)] = float(value)
        return flags

    def __getitem__(self, index):
        rgb, hsv, lab = self._views(self.image_names[index])

        label = self.general_labels[index] if self.general_labels is not None else None
        if label is not None:
            general = torch.FloatTensor(np.asarray(label, dtype="float32")).view(-1)
            general_valid = torch.tensor(1.0)
        else:
            general = torch.zeros(self.n_class)
            general_valid = torch.tensor(0.0)

        return {
            "rgb": rgb, "hsv": hsv, "lab": lab,
            "general": general, "general_valid": general_valid,
            "attr": self._flags(self.attr_targets[index]),
            "attr_mild": self._flags(self.mild_targets[index]),
            "attr_mask": self.attr_mask.clone(),
            "overall": torch.tensor(float("nan") if self.overall is None else self.overall[index]),
        }

    def __len__(self):
        return len(self.image_names)


def deepdrid_rows(frame: pd.DataFrame, image_dir: str, id_column: str = "image_id"):
    """Resolve DeepDRiD rows to (image_paths, attr_targets, overall, mild_targets), 1 = problem.

    ``frame`` is a regular-fundus label table; its ordinal Clarity / Field
    definition / Artifact columns are binarised through :func:`riqa.taxonomy.to_problem`.
    Rows whose preprocessed PNG is missing are skipped. ``overall`` keeps the
    dataset's 1 = adequate polarity.
    """
    attrs = tax.attributes_for("DeepDRiD")
    columns = tax.SOURCE_COLUMNS["DeepDRiD"]
    image_paths, attr_targets, overall, mild_targets, skipped = [], [], [], [], []

    for _, row in frame.iterrows():
        png_path = _resolve_png(image_dir, row[id_column])
        if not os.path.exists(png_path):
            skipped.append(png_path)
            continue
        image_paths.append(png_path)
        attr_targets.append({a: tax.to_problem("DeepDRiD", a, row[columns[a]]) for a in attrs})
        mild_targets.append({a: tax.to_mild_problem("DeepDRiD", a, row[columns[a]]) for a in attrs})
        overall.append(float(row.get(tax.OVERALL_COLUMNS["DeepDRiD"], float("nan"))))

    _report_skipped(skipped, "DeepDRiD frame")
    return image_paths, attr_targets, overall, mild_targets


def load_deepdrid(csv_path: str, image_dir: str, transform1=None, transform2=None,
                  id_column: str = "image_id") -> AttributeDataset:
    """Build an ``AttributeDataset`` from a DeepDRiD regular-fundus label CSV."""
    frame = pd.read_csv(csv_path)
    image_paths, attr_targets, overall, mild_targets = deepdrid_rows(frame, image_dir, id_column=id_column)
    return AttributeDataset(image_paths, attr_targets, "DeepDRiD",
                            transform1=transform1, transform2=transform2, overall=overall,
                            mild_targets=mild_targets)


def mshf_rows(frames, image_dir: str, name_column: str = "image name"):
    """Resolve MSHF rows to (image_paths, attr_targets, overall) with 1 = problem.

    ``frames`` is a mapping of sheet name to DataFrame (as ``pd.read_excel(...,
    sheet_name=None)`` returns). MSHF ships ``1 = good``, so
    :func:`riqa.taxonomy.to_problem` inverts it. Sheets lacking the attribute
    columns (e.g. ``DR-ZJU``) and rows without an image name are skipped. ``overall``
    keeps the 1 = adequate polarity.
    """
    attrs = tax.attributes_for("MSHF")
    columns = tax.SOURCE_COLUMNS["MSHF"]
    image_paths, attr_targets, overall, skipped = [], [], [], []

    for sheet in frames.values():
        if any(columns[a] not in sheet.columns for a in attrs):
            continue
        for _, row in sheet.iterrows():
            name = row.get(name_column)
            if pd.isna(name) or str(name).strip() == "":
                continue
            if any(pd.isna(row[columns[a]]) for a in attrs):
                continue
            png_path = _resolve_png(image_dir, name)
            if not os.path.exists(png_path):
                skipped.append(png_path)
                continue
            image_paths.append(png_path)
            attr_targets.append({a: tax.to_problem("MSHF", a, row[columns[a]]) for a in attrs})
            overall.append(float(row.get(tax.OVERALL_COLUMNS["MSHF"], float("nan"))))

    _report_skipped(skipped, "MSHF frames")
    return image_paths, attr_targets, overall


def load_mshf(xlsx_path: str, image_dir: str, transform1=None, transform2=None,
              name_column: str = "image name") -> AttributeDataset:
    """Build an ``AttributeDataset`` from the MSHF quality-scores workbook.

    Reading ``.xlsx`` needs the optional ``openpyxl`` dependency (extra ``datasets``).
    """
    frames = pd.read_excel(xlsx_path, sheet_name=None)
    image_paths, attr_targets, overall = mshf_rows(frames, image_dir, name_column=name_column)
    return AttributeDataset(image_paths, attr_targets, "MSHF",
                            transform1=transform1, transform2=transform2, overall=overall)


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


def train_val_split(num_rows: int, val_frac: float, seed: int = 0, stratify=None):
    """Deterministic ``(train_idx, val_idx)`` holding out ``val_frac`` of the rows.

    With ``stratify`` (one label per row) the hold-out is drawn per class so the
    validation set keeps the class balance, and a class with two or more rows
    always yields at least one validation row. ``val_frac <= 0`` (or fewer than
    two rows) returns every row for training and an empty validation set.
    """
    all_idx = np.arange(num_rows)
    if val_frac <= 0 or num_rows < 2:
        return all_idx, np.array([], dtype=int)

    rng = np.random.default_rng(seed)
    if stratify is None:
        groups = [all_idx]
    else:
        stratify = np.asarray(stratify)
        groups = [all_idx[stratify == c] for c in np.unique(stratify)]

    train_idx, val_idx = [], []
    for members in groups:
        members = rng.permutation(members)
        n_val = int(round(len(members) * val_frac))
        if n_val == 0 and len(members) >= 2:
            n_val = 1
        val_idx.extend(members[:n_val])
        train_idx.extend(members[n_val:])
    return np.sort(np.array(train_idx, dtype=int)), np.sort(np.array(val_idx, dtype=int))


def patient_id(image_path: str) -> str:
    """The patient in an EyeQ (``10009_left``) or DeepDRiD (``1_l2``) file name.

    Any other name (MSHF publishes no patient identity) is returned whole, so each
    image counts as its own patient.
    """
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return re.sub(r"_(left|right|[lr]\d+)$", "", stem)


def patient_split(image_paths, val_frac: float, seed: int = 0, stratify=None):
    """:func:`train_val_split` over patients, so nobody has images on both sides.

    Fellow eyes usually share a quality class, so splitting them apart inflates the
    held-out metrics. A patient is stratified by their worst image.
    """
    patient_of, patients = pd.factorize(np.array([patient_id(p) for p in image_paths], dtype=object))
    worst = None
    if stratify is not None:
        worst = np.zeros(len(patients), dtype=int)
        np.maximum.at(worst, patient_of, np.asarray(stratify, dtype=int))
    _, held_out = train_val_split(len(patients), val_frac, seed, stratify=worst)
    in_val = np.isin(patient_of, held_out)
    return np.flatnonzero(~in_val), np.flatnonzero(in_val)
