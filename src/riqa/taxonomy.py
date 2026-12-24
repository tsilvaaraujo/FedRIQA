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

# Ordinal scores the loader thresholds to ok/bad.
ORDINAL_DATASETS = {"DeepDRiD"}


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


def shared_attributes(datasets: Sequence[str]) -> List[str]:
    """Attributes annotated by more than one of ``datasets`` (candidates for a shared head)."""
    counts = Counter(a for d in datasets for a in attributes_for(d))
    return [a for a in ATTRIBUTES if counts[a] > 1]
