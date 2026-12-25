# FedRIQA — Federated Retinal Image Quality Assessment

Reproduction of the **MCF-Net** fundus quality model (three DenseNet-121 branches
over RGB/HSV/LAB, fused to a Good/Usable/Reject decision) packaged for two uses:

1. **Standalone / centralised training** (no federated learning) — also the
   *central ceiling* baseline.
2. **Federated training** — attached as a git **submodule** to
   [`enerfl-benchmarking`](../enerfl-benchmarking) and driven through
   `riqa.federated`, so FedAvg / FedProx run on MCF-Net with EnerFL energy
   profiling.

Built on the reproduced EyeQ/MCF-Net baseline: a shared extractor with the
general Good/Usable/Reject head, plus attribute heads and taxonomy harmonisation
for the multi-dataset clients (BRSET/DeepDRiD/MSHF). Masked aggregation and the
multi-dataset loaders come next.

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
  config.py      # RiqaConfig (defaults = tuned recipe); from_mapping for Flower run_config
  engine.py      # train_one_epoch / evaluate (pure torch; optional FedProx term)
  federated.py   # adapters for enerfl-benchmarking (no Flower import)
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
by masked aggregation on the server, which comes next. `federated.py` exposes
`build_model_attr`, `build_attr_dataloaders`, `local_train_attr` and
`local_evaluate_attr` (per-attribute accuracy / F1) for the benchmark glue.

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

## Federated use (enerfl-benchmarking)

Add as a submodule and let the benchmark import it:

```bash
cd enerfl-benchmarking
git submodule add -b main https://github.com/tsilvaaraujo/FedRIQA.git riqa
```

The benchmark's `client.py` / `server.py` route `MODEL_NAME=MCF-Net` +
`DATASET=EyeQ` into `riqa.federated`. Data paths are passed per node via
`EYEQ_TRAIN_CSV`, `EYEQ_TRAIN_IMAGES_DIR`, `EYEQ_TEST_CSV`, `EYEQ_TEST_IMAGES_DIR`
(or `EYEQ_IMAGES_ROOT` with `train/` and `test/` subdirs). Hyperparameters come
from `[tool.flwr.app.config]` keys `riqa.*`.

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

**Federated** — set `riqa.num-gpus` (per client) in the benchmark config. When a
client's node has that many GPUs, each local round runs with DDP across them
(spawned internally) and the trained weights go back to the aggregator as usual.
`num-gpus = 0` uses every visible GPU; `1` (default) keeps the single-device path.

The distributed code runs on the `gloo` CPU backend in tests, so it is validated
without a GPU; the real speedup is measured on the cluster.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests use a tiny synthetic fundus fixture (a few generated PNGs + minimal CSVs),
so they run on CPU without the real dataset.
