# Cluster scripts

Submit the FedRIQA experiment sweep to a cluster, with one backend for SLURM
(Frontier) and one for OAR (Grid5000). Each run is a single node: a self-contained
`riqa.simulate` (federated) or `riqa.train` (central ceiling) inside `riqa.sif`, so
there is no server/client orchestration. The sweep is embarrassingly parallel and
goes out as one job array.

## Layout

```
conf/cluster.conf        scheduler, partition, account, qos, paths, GPU flag, data binds
conf/experiments.conf    the matrix: tasks, algos, datasets, seeds, clients, rounds
conf/*.env.example       ready-made profiles to copy, edit and source
lib/backend_slurm.sh     sbatch submit (single + array)
lib/backend_oar.sh       oarsub submit (single + array via --array-param-file)
lib/common.sh            container detection, run-range math
generate_job_list.sh     expands experiments.conf into job_list.txt
run_one.sh               runs one line of the matrix in the container
array_task.sh            array entry: maps the task index to a job_list line
submit.sh                builds the list and submits the sweep
```

## Prerequisites

Build the image once on a login node (internet + `--fakeroot`):

```bash
bash singularity/build_images.sh --backend rocm   # Frontier; cuda or cpu elsewhere
```

Stage the dataset where the compute nodes can read it, and point `DATA_BINDS` plus
`CONTAINER_ENV` at it (host path on the left of the bind, in-container path in the
env). The container reads `EYEQ_*` / `ATTR_*` from `CONTAINER_ENV`.

## Run

Frontier (SLURM):

```bash
cd singularity && bash build_images.sh --backend rocm && cd ..   # one-time, login node
cp scripts/conf/frontier.env.example scripts/conf/frontier.env   # set PROJECT_DIR + DATA_ROOT
source scripts/conf/frontier.env
bash scripts/preprocess_datasets.sh                              # one-time; writes federation.json
bash scripts/submit.sh --account <alloc> --regen --dry-run        # inspect first
bash scripts/submit.sh --account <alloc> --throttle 4             # 4 nodes at once
```

`frontier.env` derives everything from two paths (`PROJECT_DIR`, `DATA_ROOT`), and
`preprocess_datasets.sh` crops/resizes the raw datasets staged under `DATA_ROOT`
(their shipped `eyePACS/ DeepDRiD/ MSHF/` layout) in-container and writes
`conf/federation.json` for the ones it processed, so neither file is edited by hand.
EyeQ quality labels ship in the repo under `data/eyeq/` and are filtered against the
preprocessed images.

Grid5000 (OAR):

```bash
cp scripts/conf/g5k.env.example scripts/conf/g5k.env             # edit <cluster>
source scripts/conf/g5k.env
bash scripts/submit.sh --regen --dry-run
bash scripts/submit.sh
```

`--dry-run` prints the selected runs and the plan without submitting. `--from` /
`--limit` pick a sub-range (resume), `--no-array` sends one independent job per run,
and `--when day|night` sets the OAR constraint. Every simulation writes a run record
under `RESULTS_DIR`, pinning the metrics to the seed, backend and config.

## Matrix

Edit `conf/experiments.conf` (every value is also overridable from the environment):

- `TASKS` `federation` (the headline), `simulate` and/or `central`
- `ALGOS` any of `fedavg fedprox fedavgm fedadam`
- `SEEDS`, `ROUNDS`

The **federation** task is the heterogeneous experiment: the datasets are the
clients (fixed), so the grid is only `ALGOS x SEEDS`. The set of clients comes from
`FEDERATION_FILE`, a JSON with one entry per client and its in-container paths. Copy
the example, edit the paths to match `DATA_BINDS`, and place it where the config
points (default `/project/scripts/conf/federation.json`):

```bash
cp scripts/conf/federation.example.json scripts/conf/federation.json
```

For the attribute ablation, run the federation sweep twice: `ABLATION=none` (the
default, the full federation) and `ABLATION=no-attr` (the general head trained
alone). The second run tags its records `_noattr`, so both land side by side under
`RESULTS_DIR`; compare `EyeQ/usable_f1` between them. `ABLATION=unmasked` is the
masking ablation (every head averaged over every client), tagged `_unmasked`.
`WEIGHTING=domain-balanced` weighs each dataset equally instead of by sample count,
tagged `_domainbalanced`; both default off and each tags its records so runs land
side by side. `ATTR_BACKBONE_LR_SCALE=X` multiplies the shared backbone's learning
rate on the attribute clients only, tagged `_bblrX`; `0` freezes it there, so the
quality clients alone train the backbone and its BN statistics. `LOCAL_BN_STATS=1`
evaluates each client with its own BN running statistics, tagged `_localbn`. Training
is unaffected, so the record also holds the usual aggregated-statistics test metrics
under `shared_bn/`, and no separate default run is needed to compare the two.
`SEVERITY_DECISION=1` decides quality from the attribute problems (none is Good, a mild
one Usable, a severe one Reject), tagged `_sev`. Run it with `ABLATION=none` and
`ABLATION=no-attr`: only the difference between them is owed to the attribute clients.

Training-recipe knobs for the federated runs: `CLASS_WEIGHTED=1` weights each
image in the quality loss by its class's inverse training frequency, so the rare Usable
and Reject classes count as much as Good, tagged `_cw` (compare such arms on
`EyeQ/balanced_accuracy`: validation shares the training imbalance, test does not);
`ROUND_SCHEDULE=cosine` decays the local learning rate across rounds (with
`ROUND_WARMUP=N` warmup rounds), tagged `_rscosinewN`. Both default off and tag their
records, so a recipe run sits beside its baseline under `RESULTS_DIR`.

`simulate` (one dataset partitioned IID across `CLIENTS`) and `central` are
single-dataset baselines and use `DATASETS` / `CLIENTS`. `fedprox` gets
`PROXIMAL_MU`; `fedadam` gets `ADAPTIVE_SERVER_LR` (much smaller than the default of
1, so the adaptive step does not overwrite the pretrained backbone) and
`ADAPTIVE_SERVER_TAU`. Regenerate with `generate_job_list.sh` or `submit.sh --regen`.

## Notes

- SLURM caps concurrency with `--throttle` (the array `%N`). OAR arrays run as
  resources free up, so bound them by how many nodes the reservation holds.
- A simulation uses one GPU (it is single process). With several GPUs per node, run
  more array tasks than nodes to fill them, or bind one GPU per task.

## Energy

After a sweep has **finished**, collect its per-run energy from Slurm accounting:

```
bash collect_energy.sh JOBID [JOBID ...]
```

It queries `sacct` (ConsumedEnergy, from the AcctGatherEnergy plugin, backed by the
Cray PM counters on Frontier), joins it with `job_list.txt` by array task index, and
writes `RESULTS_DIR/energy_<jobid>.csv` with `energy_j`, `energy_kwh` and `avg_w` per
run. `submit.sh` prints the exact command on submit. Wait until the jobs complete:
Slurm only finalises a step's energy when it ends. This figure is node level (the whole
node, not only the GPUs).

Each run also measures its own energy in process, written into the run record under
`energy` (`joules_by_domain` with `node` and, where the AMD/NVIDIA bindings are present,
`gpu`, plus `joules_per_device`). This comes from the `enerfl.energy` backends in the
`external/enerfl` submodule (`git submodule update --init`); `node` is the Cray PM
counters, so it cross-checks the `sacct` figure, and `gpu` adds per-device attribution.
It no-ops with no change to the run when no backend is available.
