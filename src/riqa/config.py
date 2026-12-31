"""Hyperparameters and data paths for RIQA, defaulting to Eduardo's tuned recipe.

A single ``RiqaConfig`` drives both standalone (centralised) training and the
federated client, so the two paths share one source of truth. Values default to
``Main_EyeQuality_tuned_parallel.py`` (SGD-nesterov, lr 0.004, cosine+warmup,
etc.); data paths fall back to environment variables (which vary per cluster
node).
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional

LABEL_IDX = ["Good", "Usable", "Reject"]


def _as_loss_w(value) -> List[float]:
    if isinstance(value, str):
        value = [v for v in value.replace(",", " ").split() if v]
    return [float(v) for v in value]


@dataclass
class RiqaConfig:
    # --- model ---
    n_classes: int = 3
    pretrained: bool = True

    # --- optimisation (Eduardo's tuned values) ---
    lr: float = 0.004
    momentum: float = 0.9
    weight_decay: float = 1e-4
    nesterov: bool = True
    max_grad_norm: float = 0.0  # 0 disables gradient-norm clipping
    batch_size: int = 4
    loss_w: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1, 0.1, 0.6])
    class_weighted: bool = False

    # --- schedule (used by standalone training) ---
    epochs: int = 60
    warmup_epochs: int = 5
    lr_scheduler: str = "cosine"  # cosine | step | none
    lr_step_size: int = 40
    lr_gamma: float = 0.1

    # --- federated: local work per round ---
    local_epochs: int = 1
    round_schedule: str = "none"    # none | cosine: decay the local lr across rounds
    round_warmup: int = 0           # linear warmup rounds before the decay

    # --- federated aggregation (server-side: FedOpt) ---
    server_lr: float = 1.0          # 1 for avg / momentum; smaller for adaptive
    server_momentum: float = 0.9
    server_beta1: float = 0.9
    server_beta2: float = 0.99
    server_tau: float = 1e-3

    # --- attribute client (DeepDRiD / MSHF ...); EyeQ keeps the general head ---
    dataset: str = "EyeQ"
    attr_weight: float = 1.0
    # When set, the fused quality decision reads the attribute heads' detached
    # probabilities (combine1 input grows by one per attribute), so the "why"
    # feeds the "what" while the attribute heads stay masked on general clients.
    attr_inform_decision: bool = False
    # Local lr multiplier for everything but the attribute heads on an attribute
    # client. 1 trains it like the heads; 0 freezes it and leaves the shared backbone
    # (weights and BN statistics) to the quality clients.
    attr_backbone_lr_scale: float = 1.0
    # Each client keeps its own BN running statistics and is evaluated with them, so
    # one site's image statistics never normalise another's. The BN weights are still
    # aggregated, and training is unaffected (it normalises by batch).
    local_bn_stats: bool = False
    # Weight of the overall-quality loss on attribute clients: their datasets' binary
    # verdict also trains the general heads. 0 leaves those heads to the EyeQ clients.
    attr_quality_weight: float = 0.0
    attr_train_labels: Optional[str] = None       # DeepDRiD CSV or MSHF xlsx
    attr_train_images_dir: Optional[str] = None
    attr_test_labels: Optional[str] = None
    attr_test_images_dir: Optional[str] = None

    # --- multi-GPU (DDP) ---
    # GPUs to train on per process. 1 keeps the single-device path (default);
    # >1 (or 0 = all visible) enables DDP, capped by the GPUs actually visible.
    num_gpus: int = 1
    # MCF-Net registers an unused top-level DenseNet-121 (only its classifier's
    # in_features is read), so some parameters never receive a gradient; DDP needs
    # this to tolerate them rather than error at the reduction.
    ddp_find_unused: bool = True
    # bf16 autocast over the forward passes (no-op off CUDA). The loss stays fp32,
    # so BCELoss is safe; this cuts compute and activation memory on the GPUs.
    amp: bool = False

    # --- data ---
    # Fraction of each client's training data held out for per-round validation,
    # so convergence and round selection never touch the official test set; 0
    # disables it and trains on everything.
    val_frac: float = 0.1
    # Held-out test fraction for a client that ships no official test split (e.g.
    # MSHF): a deterministic, disjoint slice carved from its own data so it still
    # reports final test metrics. Ignored when an official test split is given.
    test_frac: float = 0.2
    crop_size: int = 224
    num_workers: int = 4
    seed: int = 0
    image_root: Optional[str] = None  # dir holding train/ and test/ subdirs
    train_csv: Optional[str] = None
    test_csv: Optional[str] = None
    train_images_dir: Optional[str] = None
    test_images_dir: Optional[str] = None

    def __post_init__(self):
        self.loss_w = _as_loss_w(self.loss_w)
        self.num_gpus = int(self.num_gpus)
        if self.attr_quality_weight > 0 and self.attr_backbone_lr_scale == 0:
            raise ValueError("attr_quality_weight has no effect with attr_backbone_lr_scale=0, "
                             "which freezes the general heads on attribute clients")
        self._resolve_paths()

    def _resolve_paths(self):
        root = self.image_root or os.environ.get("EYEQ_IMAGES_ROOT")
        self.train_images_dir = (
            self.train_images_dir
            or os.environ.get("EYEQ_TRAIN_IMAGES_DIR")
            or (os.path.join(root, "train") if root else None)
        )
        self.test_images_dir = (
            self.test_images_dir
            or os.environ.get("EYEQ_TEST_IMAGES_DIR")
            or (os.path.join(root, "test") if root else None)
        )
        self.train_csv = self.train_csv or os.environ.get("EYEQ_TRAIN_CSV")
        self.test_csv = self.test_csv or os.environ.get("EYEQ_TEST_CSV")

        self.attr_train_labels = self.attr_train_labels or os.environ.get("ATTR_TRAIN_LABELS")
        self.attr_train_images_dir = self.attr_train_images_dir or os.environ.get("ATTR_TRAIN_IMAGES_DIR")
        self.attr_test_labels = self.attr_test_labels or os.environ.get("ATTR_TEST_LABELS")
        self.attr_test_images_dir = self.attr_test_images_dir or os.environ.get("ATTR_TEST_IMAGES_DIR")

    @property
    def label_idx(self) -> List[str]:
        return LABEL_IDX[: self.n_classes]
