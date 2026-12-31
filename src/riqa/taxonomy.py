"""Attribute taxonomy harmonisation across the RIQA datasets.

Maps which quality attributes each dataset annotates, under one canonical
vocabulary, so an attribute head is shared (and aggregated) only across the
clients that label it. Attributes are binary; MSHF and BRSET are released binary,
DeepDRiD's are ordinal and thresholded in the loader (see ``ORDINAL_DATASETS``).
"""
from collections import Counter
from typing import Dict, List, Sequence

# Order is the attribute-head and mask order.
ATTRIBUTES: List[str] = ["focus", "illumination", "contrast", "clarity", "field", "artifact"]

DATASET_ATTRIBUTES: Dict[str, List[str]] = {
    "EyeQ": [],
    "BRSET": ["focus", "illumination", "field", "artifact"],
    "DeepDRiD": ["artifact", "clarity", "field"],
    "MSHF": ["illumination", "contrast", "clarity"],
}

# Canonical attribute -> column in each dataset's label file (BRSET once credentialed).
SOURCE_COLUMNS: Dict[str, Dict[str, str]] = {
    "DeepDRiD": {"artifact": "Artifact", "clarity": "Clarity", "field": "Field definition"},
    "MSHF": {"illumination": "illumination", "contrast": "contrast", "clarity": "clarity"},
    "BRSET": {},
}

# Binary overall-quality column, 1 = adequate in both datasets.
OVERALL_COLUMNS: Dict[str, str] = {"DeepDRiD": "Overall quality", "MSHF": "Overall"}

# Ordinal attribute scores binarised to a problem flag (1 = problem), per each
# dataset's own scoring rubric. "ge"/"le" n: problem when score >= / <= n.
# DeepDRiD scores on {1,4,6,8,10} (artifact also 0); the cut is the gradability
# boundary at the "6" rung: artifact reaching the macula, loss of the level-3
# vascular arch with lesions, or a missing optic disc / macula.
ORDINAL_PROBLEM_CUTS = {
    "DeepDRiD": {
        "artifact": ("ge", 6),
        "clarity": ("le", 4),
        "field": ("le", 4),
    },
}

ORDINAL_DATASETS = set(ORDINAL_PROBLEM_CUTS)


def binarize_problem(dataset: str, attribute: str, score) -> int:
    """Map an ordinal quality score to 1 (problem) or 0 (ok) per the dataset rubric."""
    op, cut = ORDINAL_PROBLEM_CUTS[dataset][attribute]
    s = float(score)
    return int(s >= cut) if op == "ge" else int(s <= cut)


# Binary datasets released with 1 = adequate (good); inverted to 1 = problem.
# Confirmed for MSHF by cross-tabbing each attribute against the Overall flag.
GOOD_IS_ONE = {"MSHF"}


def to_problem(dataset: str, attribute: str, raw) -> int:
    """Raw dataset score -> 1 (problem) or 0 (ok), in the project convention."""
    if dataset in ORDINAL_PROBLEM_CUTS:
        return binarize_problem(dataset, attribute, raw)
    v = int(float(raw))
    return 1 - v if dataset in GOOD_IS_ONE else v


def attributes_for(dataset: str) -> List[str]:
    if dataset not in DATASET_ATTRIBUTES:
        raise KeyError(f"unknown dataset {dataset!r}; known: {sorted(DATASET_ATTRIBUTES)}")
    return list(DATASET_ATTRIBUTES[dataset])


def attribute_index(name: str) -> int:
    return ATTRIBUTES.index(name)


def attribute_mask(dataset: str) -> List[bool]:
    """Boolean vector over :data:`ATTRIBUTES`: True where ``dataset`` annotates it."""
    present = set(attributes_for(dataset))
    return [a in present for a in ATTRIBUTES]


def annotated_attributes(datasets: Sequence[str]) -> List[str]:
    """Attributes annotated by at least one of ``datasets``: the heads that get trained."""
    present = {a for d in datasets for a in attributes_for(d)}
    return [a for a in ATTRIBUTES if a in present]


def shared_attributes(datasets: Sequence[str]) -> List[str]:
    """Attributes annotated by more than one of ``datasets`` (candidates for a shared head)."""
    counts = Counter(a for d in datasets for a in attributes_for(d))
    return [a for a in ATTRIBUTES if counts[a] > 1]
