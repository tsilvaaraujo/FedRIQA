# FedRIQA — Federated Retinal Image Quality Assessment

Reproduction of the **MCF-Net** fundus quality model (three DenseNet-121 branches
over RGB/HSV/LAB, fused to a Good/Usable/Reject decision) packaged for two uses:

1. **Centralised training** (`riqa.train`) — also the *central ceiling* baseline.
2. **Federated training** (`riqa.simulate`) — FedAvg, FedProx, FedAvgM and the
   adaptive FedAdam over IID clients in a single process, reproducible from this
   repository alone (no Flower needed).

Per-run **energy** is measured through the vendored `enerfl` submodule
(`external/enerfl`); see [Energy measurement](#energy-measurement).

Built on the reproduced EyeQ/MCF-Net baseline: a shared extractor with the
general Good/Usable/Reject head, plus attribute heads and taxonomy harmonisation
for the multi-dataset clients (BRSET/DeepDRiD/MSHF). Masked aggregation
(`aggregate.py`) and the multi-dataset loaders are in place.

## Design choices

- **Official EyeQ split kept intact.** We train on `Label_EyeQ_train.filtered.csv`
  and evaluate on `Label_EyeQ_test.filtered.csv` as released. We do **not**
  re-stratify or merge+re-divide the data — that would change the class
  distribution and break comparability with the EyeQ/MCF-Net literature.
- **Federated partitioning is IID and non-destructive**: each client gets a
  disjoint, deterministic shard of the official train set (`iid_partition`), and
  the official test set in aggregate.
- **Eduardo's tuned recipe reused**: SGD-nesterov, lr 0.004, cosine + warmup,
  tuned augmentations, weighted 5-head BCE (`loss_w=[.1,.1,.1,.1,.6]`), optional
  class weighting. DDP and any data re-division are dropped.

## Layout

```
src/riqa/
  model.py       # dense121_mcs (MCF-Net) + dense121_mcs_attr (attribute heads)
  transforms.py  # train/eval transforms (Eduardo's recipe)
  data.py        # MCFDataset (EyeQ) + AttributeDataset (load_deepdrid/load_mshf), iid_partition
  loss.py        # mcf_loss (general) + masked_attribute_loss / multitask_loss
  taxonomy.py    # canonical attributes + per-dataset map (harmonisation)
  metric.py      # compute_metric (quadratic kappa, per-class F1/AUC, ...)
  config.py      # RiqaConfig (defaults = tuned recipe)
  engine.py      # train_one_epoch / evaluate (pure torch; optional FedProx term)
  aggregate.py   # masked weighted FedAvg (one source of truth, server-side)
  federated.py   # shared FL adapters used by simulate (no Flower import)
  simulate.py    # self-contained federated runner (FedAvg/FedProx, no Flower)
  energy.py      # per-run energy via the vendored enerfl submodule
  repro.py       # determinism (seeding) + run records
  train.py       # standalone centralised CLI
  fundus_prep.py # EyeQ FOV crop (vendored; OpenCV)
  preprocess.py  # offline preprocessing CLI (raw -> processed PNGs + filtered CSV)
```

## Attribute heads and taxonomy

On top of the shared MCF-Net extractor, `dense121_mcs_attr` adds one binary head
per quality attribute over the fused `3 * num_ftrs` colour-space feature, next to
the general Good/Usable/Reject head (which stays unchanged and FedAvg-compatible).
The attributes (the "why" a reject happened) are the explainability mechanism and
the lever on the hard Usable class.

`taxonomy.py` is the harmonisation map: a canonical attribute vocabulary (`focus,
illumination, contrast, clarity, field, artifact`) and which attributes each
dataset annotates, so each attribute head is aggregated only over the clients
that label it (masked aggregation, server side).

| Dataset | Attributes | Labels |
|---|---|---|
| BRSET | focus, illumination, field, artifact | binary |
| DeepDRiD | artifact, clarity, field | ordinal, thresholded |
| MSHF | illumination, contrast, clarity | binary |
| EyeQ | none (general head only) | anchor / pretrain |

`loss.py` adds `masked_attribute_loss` (BCE only over the client's annotated
attributes) and `multitask_loss` (general MCF loss + weighted attribute loss).

`data.py` loads each attribute dataset with `load_deepdrid` / `load_mshf` into an
`AttributeDataset`. Every item carries the three colour-space views plus, in the
canonical attribute order, the problem flags (`1 = problem`) and a presence mask,
so one training loop serves every client and the loss masks to its attributes.
Raw scores are harmonised through `taxonomy.to_problem`: DeepDRiD's ordinal
scores are cut at the gradability rung, and MSHF (shipped `1 = good`) is inverted.

Every client trains one shared model, `dense121_mcs_attr` (all attribute heads
plus the general head). EyeQ trains the general head (`train_one_epoch`); an
attribute client trains only the heads it annotates (`train_one_epoch_attr` with
`masked_attribute_loss`), so the other heads get no gradient and are reconciled
by masked aggregation (`aggregate.py`). `federated.py` exposes
`build_model_attr`, `build_attr_dataloaders`, `local_train_attr` and
`local_evaluate_attr` (per-attribute accuracy / F1) for the attribute clients.

## Preprocessing (raw fundus images → processed images)

The training code reads the **processed** EyeQ images (square, field-of-view
cropped, 800×800 PNG). EyeQ builds those offline from the raw EyePACS `.jpeg`
images, and the `*.filtered.csv` label files are exactly the list of images that
preprocessed successfully. Run this once per split when you only have the raw
images (requires the `preprocess` extra, which pulls in OpenCV):

```bash
pip install -e ".[preprocess]"
python -m riqa.preprocess process \
  --raw-dir /data/EyeQ/original_img/train --out-dir /data/EyeQ/train \
  --csv /data/EyeQ/Label_EyeQ_train.csv \
  --filtered-csv /data/EyeQ/Label_EyeQ_train.filtered.csv
python -m riqa.preprocess process \
  --raw-dir /data/EyeQ/original_img/test --out-dir /data/EyeQ/test \
  --csv /data/EyeQ/Label_EyeQ_test.csv \
  --filtered-csv /data/EyeQ/Label_EyeQ_test.filtered.csv
```

This reproduces EyeQ's FOV crop (`process_without_gb`, no Gaussian-blur
subtraction) + resize, and writes the filtered label CSVs the training step
consumes. `filter-csv` is also available as a standalone subcommand.

## Standalone training

```bash
pip install -e .
python -m riqa.train \
  --train-csv  /data/EyeQ/Label_EyeQ_train.filtered.csv  --train-images-dir /data/EyeQ/train \
  --test-csv   /data/EyeQ/Label_EyeQ_test.filtered.csv   --test-images-dir  /data/EyeQ/test \
  --epochs 60 --batch-size 16
```

## Federated training (self-contained)

`riqa.simulate` runs federated training in a single process, so the federated
results are reproducible from this repository alone, without Flower or the
benchmark. It shards one dataset IID across virtual clients, trains each with the
`federated.py` adapters, and aggregates with the masked rules in `aggregate.py`.

```bash
python -m riqa.simulate --rounds 20 --clients 4 --algo fedprox --proximal-mu 0.1 \
  --train-csv /data/EyeQ/Label_EyeQ_train.filtered.csv --train-images-dir /data/EyeQ/train \
  --test-csv  /data/EyeQ/Label_EyeQ_test.filtered.csv  --test-images-dir  /data/EyeQ/test \
  --seed 0 --record runs/fedprox.json
```

Everything is deterministic for a given `--seed`: `repro.seed_everything` seeds
Python / NumPy / PyTorch and turns on deterministic algorithms, and the
DataLoaders seed their worker processes, so the same seed reproduces the same
weights (a test asserts it). `--record` writes a JSON pinning the metrics to the
seed, config and package version.

The GPU path runs on both CUDA (NVIDIA) and ROCm (AMD, e.g. Frontier's MI250X)
with no code change: the backend is auto-detected, the one CUDA-only determinism
knob (`CUBLAS_WORKSPACE_CONFIG`) is set only there, and each run record pins the
backend and torch build so AMD and NVIDIA results stay distinguishable.

### Aggregation methods (`--algo`)

By default all are *masked*: a parameter is combined only over the clients that
trained it, so the general head and each attribute head aggregate over just their
annotators. `--ablation unmasked` averages every head over every client instead,
the baseline that masking is measured against.

| `--algo` | What it changes | Notes |
|---|---|---|
| `fedavg` | — | weighted mean (`n_k`), the baseline |
| `fedprox` | local objective | adds the proximal term `--proximal-mu` (heterogeneity) |
| `fedavgm` | server update | momentum on the aggregated pseudo-gradient |
| `fedadam` | server update | adaptive server optimiser (Reddi et al., 2021) |

The server optimisers share one weighted pseudo-gradient (`aggregate_delta`) and a
`ServerOptimizer` update rule, tuned with `--server-lr` / `--server-momentum` /
`--server-beta1` / `--server-beta2` / `--server-tau` (the adaptive method usually
wants a smaller `--server-lr` than the default of 1). `--weighting` picks the client
weight: `proportional` (sample count, the default) or `domain-balanced` (each dataset
weighs equally regardless of its size).

### Multi-dataset federation (`--federation`)

The headline experiment is heterogeneous: one dataset per client, not a single
dataset partitioned. Each client trains the same `dense121_mcs_attr` but only the
heads it has labels for (EyeQ the general quality head, each attribute dataset its
annotated attributes), so masked aggregation combines each head over just the
clients that annotate it and the backbone over all. The federation is fixed; the
sweep varies only `--algo` (with `--seed` as repetition).

```bash
python -m riqa.simulate --rounds 50 --algo fedprox --federation federation.json \
  --seed 0 --record runs/fedprox.json
```

`federation.json` lists one entry per client, each overriding the shared config
with its dataset and paths:

```json
[
  {"dataset": "EyeQ", "train_csv": ".../Label_EyeQ_train.filtered.csv",
   "train_images_dir": ".../train", "test_csv": ".../Label_EyeQ_test.filtered.csv",
   "test_images_dir": ".../test"},
  {"dataset": "DeepDRiD", "attr_train_labels": ".../deepdrid.csv",
   "attr_train_images_dir": ".../images", "attr_test_labels": ".../deepdrid_test.csv",
   "attr_test_images_dir": ".../test_images"},
  {"dataset": "MSHF", "attr_train_labels": ".../mshf.xlsx",
   "attr_train_images_dir": ".../images"}
]
```

Metrics come back keyed by dataset (`EyeQ/kappa`, `DeepDRiD/attr/clarity/auroc`,
`DeepDRiD/attr/macro_f1`, ...). Each attribute head reports AUROC (threshold-free,
where the test set has both classes), balanced accuracy, F1 and accuracy, plus the
macros over the client's annotated attributes. The run prints a per-dataset table of
these; `riqa.explain.format_attribute_table` renders the same table from a run
record. The general (EyeQ) client also reports how consistent its decision is with the
attribute heads: `EyeQ/fidelity/reject_coverage`, the fraction of rejected images where
an attribute head flags a problem; `EyeQ/fidelity/good_silence`, the fraction of Good
images with none flagged; `EyeQ/fidelity/reject_auroc`, how well the highest attribute
probability separates Reject from Good without a threshold; and
`EyeQ/fidelity/fire_rate/{attribute}/{class}`, how often each head fires per predicted
class. Only attributes some client annotates count, so `--ablation no-attr` reports
none of these. `--record` also saves the final model next to the JSON (`.pth`), so a
metric can be recomputed without retraining. `--clients` and `--dataset` are ignored in this mode. Every
aggregator works here.

`--ablation no-attr` drops the attribute clients and trains the general head
alone, the baseline for the attribute ablation: run the same federation with and
without it and compare `EyeQ/usable_f1`. The attribute sites carry only attribute
supervision, so the gain the full federation shows over this arm is attributable to
the attribute mechanism.

`--ablation unmasked` keeps every client but drops the masking, averaging each head
over all clients (including those that never annotate it). Comparing it against the
masked default isolates the effect of masked aggregation.

## Energy measurement

Training energy is measured per run through the vendored **enerfl** submodule
(`external/enerfl`), which training imports without Flower. Initialise it once
after cloning (or clone with `--recurse-submodules`):

```bash
git submodule update --init external/enerfl
```

`riqa.simulate` wraps training in `energy.measure_energy`, which auto-detects the
available `enerfl.energy` backends and writes the totals into the run record under
`energy`: `joules_by_domain` (`cpu`, `dram`, `gpu`, `node`, kept separate so node
and GPU energy are never double-counted) and `joules_per_device`. Backends are
`amdsmi` (per-GCD GPU energy), `pm_counters` (whole-node energy from
`/sys/cray/pm_counters`, e.g. Frontier), and `nvml` / `rapl` / `hwmon`. With no
backend present it is a no-op (empty `energy`), so a run never depends on it.

On a Slurm cluster, `scripts/collect_energy.sh` also reports whole-node energy per
job from `sacct` (`ConsumedEnergy`), independent of the submodule.

## Multi-GPU (DDP)

Both paths can use several GPUs on one node. The single-GPU / CPU behaviour is
unchanged when there is one device.

**Standalone** — launch with `torchrun`; the data is sharded with a
`DistributedSampler`, gradients are averaged each step, and rank 0 evaluates and
checkpoints:

```bash
torchrun --standalone --nproc_per_node=4 -m riqa.train \
  --train-csv .../Label_EyeQ_train.filtered.csv --train-images-dir .../train \
  --test-csv  .../Label_EyeQ_test.filtered.csv  --test-images-dir  .../test \
  --epochs 60 --batch-size 16
```

**Federated** — pass `--num-gpus N` (per client) to `riqa.simulate`. When a
client's node has that many GPUs, each local round runs with DDP across them
(spawned internally) and the trained weights go back to the aggregator as usual.
`--num-gpus 0` (the default) uses every visible GPU; `1` keeps the single-device path.

The distributed code runs on the `gloo` CPU backend in tests, so it is validated
without a GPU; the real speedup is measured on the cluster.

## Singularity / Apptainer (cluster)

One image runs both the standalone trainer and the federated simulation on a
cluster, with no Flower or benchmark needed. `singularity/build_images.sh` holds
the torch wheel pins and builds `riqa.sif` for the chosen backend:

```bash
cd singularity
./build_images.sh --backend rocm   # AMD (Frontier MI250X); use cuda or cpu otherwise
```

The image carries torch and the data dependencies; the repo is bind-mounted at run
time, so code changes need no rebuild and the git commit pins the code. Run a
federated simulation from the repo root on a GPU node:

```bash
apptainer run --rocm -B "$PWD:/project" singularity/riqa.sif \
  -m riqa.simulate --algo fedavg --num-clients 4 --rounds 50 --seed 0 \
  --record runs/fedavg.json
```

Use `--nv` instead of `--rocm` on NVIDIA. The torch ROCm wheel bundles its own
runtime and `--rocm` exposes the host GPU driver, so the slim Python base is
enough. The run record pins the backend, so AMD and NVIDIA results stay apart.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests use a tiny synthetic fundus fixture (a few generated PNGs + minimal CSVs),
so they run on CPU without the real dataset.
