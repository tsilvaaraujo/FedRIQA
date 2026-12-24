"""RIQA — federated, explainable retinal image quality assessment (MCF-Net/EyeQ).

A self-contained package reproducing the MCF-Net quality model and the tuned
EyeQ training recipe, usable two ways:

- **Standalone / centralised** (no Flower):  ``python -m riqa.train ...`` — also
  the "central ceiling" baseline.
- **Federated**: vendored as a git submodule into ``enerfl-benchmarking`` and
  driven through the adapters in :mod:`riqa.federated`.

It deliberately keeps the **official** EyeQ train/test division (no
re-stratification that would alter the class distribution).
"""
from .config import RiqaConfig
from .model import DenseNet121_v0, dense121_mcs, dense121_mcs_attr

__all__ = ["RiqaConfig", "dense121_mcs", "dense121_mcs_attr", "DenseNet121_v0"]
__version__ = "0.1.0"
