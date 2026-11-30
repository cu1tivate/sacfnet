# Reproducing the paper results

Every number and figure in the paper comes from the scripts in this repository.
This document lists the commands in the order they were run, the runtime on the
reference machine, and the content of each output file.

The commands assume the repository root as the working directory and the package
installed in editable mode (`python -m pip install -e .`).

---

## Step 0 — environment

| Component | Version used |
|---|---|
| Python | 3.9.17 |
| PyTorch | 2.0.1 + cu118 |
| NumPy | 1.25.2 |
| SciPy | 1.13.0 |
| GPU | one NVIDIA RTX 3090, 24 GB |

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Step 1 — build the datasets

One directory per Reynolds number, each produced from its own Fluent ASCII
export:

```bash
for RE in 100 3900 20000; do
  python scripts/prepare_data.py \
      --data /path/to/fluent/exports/Re$RE \
      --out  /path/to/data/field_data$RE \
      --cyl-x 0.1 --cyl-y 0.1 \
      --D 0.01 --k 5 --ny 100 --nx 200 --max-frames 2000
done
```

Expected output per case: `fields.npy` of shape `(2000, 100, 200, 4)`, float32,
640 MB; `grid.npz`; `meta.json`. See [`../data/README.md`](../data/README.md) for
the full description.

Runtime: about 3 minutes per case for the interpolation, on CPU.

---

## Step 2 — smoke test

```bash
python tests/test_smoke.py
```

Checks the model shapes and the parameter count (2 856 228), the dataset shapes
and the sensor-count convention, the finiteness and differentiability of the
loss, and one complete training epoch on the synthetic sample. Runtime: about
1 minute on CPU.

---

## Step 3 — dense reference configuration

For each Reynolds number, train the fully observed model. Every sparse
configuration is initialised from the matching dense checkpoint.

```bash
python -m sacfnet.train \
    --data-root /path/to/data/field_data100 \
    --save-dir  runs/R100_dense \
    --sparse-k  1 --seq-len 10 --batch-size 8 \
    --epochs 200 --patience 50 --lr 2e-4 --alpha 0.85 --seed 42
```

Repeat for `field_data3900` and `field_data20000`.

Outputs: `best.pt` (model weights, best validation loss and its epoch),
`history.json` (per-epoch train loss, validation loss, `U %`, `V %`),
`train.log`.

Runtime: roughly one minute per epoch for the dense Re=100 configuration, i.e.
about two to three hours for 200 epochs on a single RTX 3090. The denser
Reynolds numbers and the sparse configurations differ; the sparse ones are
faster because the sensor set is smaller.

---

## Step 4 — sparse configurations

```bash
for K in 2 4 8 16; do
  python -m sacfnet.train \
      --data-root /path/to/data/field_data100 \
      --save-dir  runs/R100_sparse_sk$K \
      --sparse-k  $K --seq-len 10 --batch-size 8 \
      --epochs 200 --patience 50 --lr 2e-4 --alpha 0.85 --seed 42 \
      --init-ckpt runs/R100_dense/best.pt
done
```

Or drive the whole grid with

```bash
python scripts/train_grid.py \
    --data-root "/path/to/data/field_data{re}" \
    --out-dir   runs \
    --res 100 3900 20000 \
    --ks   1 2 4 8 16 \
    --concurrency 3
```

`train_grid.py` runs the dense configurations first, then the sparse ones with
`--init-ckpt` pointing at the dense checkpoint of the same Reynolds number, and
writes a summary to `runs/grid_summary.json`.

---

## Step 5 — single-step evaluation

```bash
python -m sacfnet.eval \
    --ckpt      runs/R100_sparse_sk2/best.pt \
    --data-root /path/to/data/field_data100 \
    --sparse-k  2 --split test \
    --out       results/R100_sk2_eval.json
```

Repeat over all Reynolds numbers and all `k`.

The output JSON carries, for the z-score and the physical space separately, the
mean, standard deviation, median, minimum and maximum of the per-frame
relative L2 error of `U` and `V`, plus the sensor count, the observation ratio
and the metadata of the run.

**Metric.** `relL2_pct = 100 * ||pred - true||_2 / ||true||_2`, evaluated on the
fluid domain only (the cylinder interior is masked out), in physical units, per
frame, and averaged over the frames of the split. `U` and `V` are always
reported separately.

---

## Step 6 — autoregressive rollout

```bash
python -m sacfnet.rollout \
    --ckpt      runs/R100_sparse_sk2/best.pt \
    --data-root /path/to/data/field_data100 \
    --re 100 --sparse-k 2 \
    --horizons 100 200 400 \
    --out results/R100_sk2_rollout.json
```

**Protocol.** Pure closed loop: the ground truth enters the model only at step
0, every later input is the model's own prediction. Step `h` is scored against
frame `t0 + h - 1`. Start frames are `t0 = 1400, 1410, 1420, ...` up to
`1988 - H`, ten starts by default. The evaluation sensor layout is fixed with
seed 42.

The output JSON carries, per horizon: the start frames, the number of shedding
cycles the horizon covers, the median and the interquartile range of the
per-step error for `U` and `V`, the terminal error of each start, the
cumulative RMSE and the wall-clock time of the rollout loop.

Runtime: the 400-step horizon of one configuration takes a few minutes on a
GPU, since every step is a full forward pass over ten frames.

---

## Step 7 — parameter budget

```bash
python -c "from sacfnet.model import SACFNet; \
m = SACFNet(); \
print(sum(p.numel() for p in m.parameters()))"
```

The 2 856 228 parameters split as 64.4 % recurrent module, 17.8 % encoder,
11.7 % decoder.

---

## Notes on reproducibility

* **Randomness.** Every script takes `--seed` and seeds `random`, `numpy` and
  `torch`. The sensor layout of the evaluation splits is drawn with a fixed
  generator seeded independently of the training seed, so the evaluation
  lattice is identical across configurations and does not move when the
  training seed changes.
* **Normalisation.** Statistics are computed on the training split only.
* **Cylinder masking.** The cylinder interior is excluded from the loss, from
  the metrics and from the rollout scoring.
* **Hardware.** The timings above were measured on a single RTX 3090 with
  `OMP_NUM_THREADS=4`. Peak GPU memory for one dense configuration is a few
  gigabytes; several configurations can share one GPU.
