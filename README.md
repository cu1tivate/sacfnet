# SACF-Net

Reference implementation of **SACF-Net**, a forecasting network for unsteady cylinder
wakes observed on a sparse lattice.

The repository contains the model, the data pipeline, the training loop, the
evaluation script and the autoregressive rollout script used in the paper.

> **No trained weights are distributed with this repository.** Every result in the
> paper is reproduced by running the training scripts on the dataset described in
> [`data/README.md`](data/README.md).
>
> **Ablation variants are not included.** Only the final architecture is published
> here.

---

## 1. Task

Given `T = 10` consecutive frames of the velocity field observed on a sparse
subset of a rectangular window around a circular cylinder, the network predicts
the **full** velocity field of the following frame.

The target frame shares no data with the input, so this is a forecasting problem
rather than a same-frame interpolation problem. Two operating modes are supported:

| Mode | Input | Output |
|---|---|---|
| Single step | 10 observed frames | field at `t + 1` |
| Autoregressive rollout | 10 observed frames | fields at `t + 1 ... t + H` |

Sparsity is controlled by the sampling stride `k`. A stride of `k` keeps one
observation out of every `k x k` block of the fluid grid, so the observation ratio
is `1 / k²`:

| `k` | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| observation ratio | 100 % | 25 % | 6.25 % | 1.56 % | 0.39 % |

---

## 2. Model

```
sparse frames (B, T, 2, 100, 200)
        |
   UNet encoder, 5 levels, channel attention at every level,
   spatial attention at the bottleneck
        |
   bottleneck (B, T, 128, 6, 12)  <- spatial topology preserved
        |
   ConvLSTM, 2 layers, 128 hidden channels, 3x3 kernels
        |
   temporal fusion of the four skip scales
        |
   UNet decoder, 4 levels
        |
   U, V on the full (100, 200) grid
```

The recurrent bottleneck keeps the `6 x 12` spatial layout of the encoder instead
of flattening it, which is the property the paper identifies as determining
whether small-scale vortex kinematics survive sparsification.

| Component | Share of parameters |
|---|---|
| Recurrent module | 64.4 % |
| Encoder | 17.8 % |
| Decoder | 11.7 % |
| **Total** | **2,856,228** |

The training objective is a weighted sum of a masked MSE term and a masked SSIM
term, applied to `U` and `V` separately and masked outside the cylinder:

```
L = sum over {U, V} of [ alpha * MSE_masked + (1 - alpha) * SSIM_masked ]
```

with `alpha = 0.85` by default.

---

## 3. Repository layout

```
sacfnet/
├── sacfnet/
│   ├── model.py         network definition
│   ├── data.py          dataset, sensor sampling, train/val/test split
│   ├── loss.py          masked MSE + masked SSIM objective
│   ├── train.py         training entry point
│   ├── eval.py          single-step evaluation
│   └── rollout.py       autoregressive closed-loop rollout
├── scripts/
│   ├── prepare_data.py  Fluent ASCII export -> fields.npy + grid.npz + meta.json
│   ├── make_sample_data.py  regenerate the synthetic sample dataset
│   └── train_grid.py    run the full Reynolds-number x sparsity grid
├── data/
│   ├── README.md        how the dataset was produced
│   └── sample/          small synthetic dataset for the smoke test
├── docs/
│   └── REPRODUCE.md     step-by-step reproduction of the paper tables
└── tests/
    └── test_smoke.py    shape, parameter-count, loss and one-epoch checks
```

---

## 4. Installation

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Reference environment: Python 3.9, PyTorch 2.0.1 + CUDA 11.8, NumPy 1.25,
SciPy 1.13. A CUDA GPU is strongly recommended; the smoke test also runs on CPU.

---

## 5. Quick start

The repository ships a small synthetic dataset (`data/sample`, 40 frames) so that
the full pipeline can be exercised without a CFD licence or a 640 MB download.

```bash
python tests/test_smoke.py
```

The test materialises the sample dataset into a temporary directory, checks the
model shapes and parameter count, checks the dataset and sensor-count
conventions, checks that the loss is finite and differentiable, and runs one
training epoch end to end. It can also be run under pytest:

```bash
python -m pytest tests -q
```

---

## 6. Data

The full dataset is not hosted here. `scripts/prepare_data.py` converts a Fluent
ASCII export into the arrays the code consumes, and `data/README.md` documents the
simulation setup, the resampling grid, the split boundaries and the file checksums.

```bash
python scripts/prepare_data.py \
    --data  /path/to/fluent/ascii/exports \
    --out   /path/to/output \
    --cyl-x 0.0 --cyl-y 0.0
```

The output directory contains

| File | Content |
|---|---|
| `fields.npy` | `(n_frames, 100, 200, 4)` float32, channels `U, V, P, |vorticity|` |
| `grid.npz` | `X`, `Y`, `x_1d`, `y_1d`, `cylinder_mask`, `valid_mask` |
| `meta.json` | geometry, time step, interpolation settings, split boundaries |

---

## 7. Training

```bash
python -m sacfnet.train \
    --data-root /path/to/dataset \
    --save-dir  runs/R100_sparse_sk2 \
    --sparse-k  2 \
    --seq-len   10 \
    --batch-size 8 \
    --epochs    200 \
    --patience  50 \
    --lr        2e-4 \
    --alpha     0.85 \
    --seed      42
```

Sparse configurations can be initialised from the matching dense checkpoint with
`--init-ckpt runs/R100_dense/best.pt`. The full grid used in the paper is driven
by

```bash
python scripts/train_grid.py \
    --data-root "/path/to/data/field_data{re}" \
    --out-dir   runs \
    --res 100 3900 20000 \
    --ks   1 2 4 8 16 \
    --concurrency 3
```

Each run writes `best.pt`, `history.json` and `train.log` into its save directory.
Training uses early stopping on the validation loss with a patience of 50 epochs.

---

## 8. Evaluation

```bash
python -m sacfnet.eval \
    --ckpt      runs/R100_sparse_sk2/best.pt \
    --data-root /path/to/dataset \
    --sparse-k  2 \
    --split     test \
    --out       results/R100_sk2.json
```

The reported quantity is the masked relative L2 error

```
relL2_pct = 100 * ||pred - true||_2 / ||true||_2
```

computed in physical units on the fluid domain (the cylinder interior is
excluded), separately for `U` and `V`, per frame, and then averaged over frames.
The script reports the z-score and the physical-space variants of the same
quantity.

---

## 9. Autoregressive rollout

```bash
python -m sacfnet.rollout \
    --ckpt      runs/R100_sparse_sk2/best.pt \
    --data-root /path/to/dataset \
    --re        100 \
    --sparse-k  2 \
    --horizons  100 200 400 \
    --out       results/R100_sk2_rollout.json
```

The rollout is a pure closed-loop simulation: the ground truth enters only at
step 0, and every subsequent input is the model's own prediction. Step `h` is
scored against frame `t0 + h - 1`. Start frames are `t0 = 1400, 1410, ...`
(step 10) up to `1988 - H`, ten starts by default. The output JSON holds the
median and the interquartile range of the per-step error, the terminal error of
each start, the number of shedding cycles covered by each horizon, and the
wall-clock time of the rollout loop.

---

## 10. Reproducing the paper

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists the commands, the runtime and the
expected output of every table and figure of the paper, in order.

---

## 11. Before you publish

Three fields still carry placeholders and must be filled in before the repository
is made public.

| File | Field | Placeholder |
|---|---|---|
| `CITATION.cff` | `authors[].name` | `SACF-Net authors` |
| `CITATION.cff` | `title` | `SACF-Net: sparse cylinder-wake forecasting with a spatially structured recurrent state` |
| `CITATION.cff` | `repository-code` | `https://github.com/<your-github-username>/sacfnet` |

The repository is otherwise complete: `LICENSE`, `CITATION.cff`, `README.md` and
`.gitignore` are in place, the largest single file is 4.9 MB, and no trained
weights are included.

---

## 12. Citation

See [`CITATION.cff`](CITATION.cff). If you use this code, please cite the
associated paper.

---

## 13. License

MIT, see [`LICENSE`](LICENSE).
