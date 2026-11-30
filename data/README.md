# Dataset

The full CFD dataset is not hosted in this repository. It is large (640 MB per
Reynolds number as `fields.npy`) and it is derived from an ANSYS Fluent
simulation. This document states how it was produced, how to regenerate it from
your own Fluent export, and what the small synthetic sample shipped under
`sample/` is.

---

## 1. Simulation setup

Two-dimensional incompressible flow past a circular cylinder.

| Quantity | Symbol | Value |
|---|---|---|
| Cylinder diameter | `D` | 0.01 m |
| Cylinder radius | `R` | 0.005 m |
| Density | `rho` | 1000 kg/m³ |
| Dynamic viscosity | `mu` | 0.001 Pa·s |

The Reynolds number is `Re = rho * U_inf * D / mu`, so the free-stream velocity
follows from the target Reynolds number:

| `Re` | `U_inf` (m/s) | time step `dt` (s) | Strouhal number `St = f * D / U_inf` |
|---|---|---|---|
| 100 | 0.01 | 0.03 | 0.165 |
| 3900 | 0.39 | 0.001 | 0.239 |
| 20000 | 2.00 | 0.00025 | 0.240 |

Each case is run for 2000 time steps, sampled after the initial transient has
decayed. The mesh, the turbulence model and the remaining solver settings are
not fixed by this repository; they are properties of the case described in the
paper. The post-processing pipeline below is independent of them.

**Time-step convention.** The frames are evenly spaced in physical time by `dt`.
Do not reuse the time step of a different Reynolds number: the shedding period
scales with it.

---

## 2. Export format

Write the solution to an ASCII file per time step, one column per quantity, with
this header line:

```
nodenumber     x-coordinate     y-coordinate     total-pressure       x-velocity       y-velocity    vorticity-mag
```

Seven columns per node, one node per line:

| # | Column | Unit | Used as |
|---|---|---|---|
| 0 | `nodenumber` | - | ignored |
| 1 | `x-coordinate` | m | grid position |
| 2 | `y-coordinate` | m | grid position |
| 3 | `total-pressure` | Pa | channel 2 of `fields.npy` |
| 4 | `x-velocity` | m/s | channel 0 of `fields.npy` |
| 5 | `y-velocity` | m/s | channel 1 of `fields.npy` |
| 6 | `vorticity-mag` | 1/s | channel 3 of `fields.npy` |

File names carry the iteration index, e.g. `fluent-ICM-3-0000_re100-18001`, and
are ordered by that index.

> The exported vorticity column is the **magnitude** of the vorticity vector, as
> produced by the Fluent export. Its sign is not recoverable from this column.
> The training and evaluation code use only channels 0 and 1, so this does not
> affect any reported metric.

---

## 3. Resampling onto the training grid

The mesh is unstructured and much finer than the grid the network works on. The
solution is interpolated onto a regular grid with inverse distance weighting:

* target grid: `100 x 200` points (`y x x`), uniform in physical space;
* window: `[-1.5 D, 10 D] x [-2 D, 2 D]` relative to the cylinder centre,
  i.e. `x [0.085, 0.200] m` and `y [0.080, 0.120] m` for a cylinder centred at
  `(0.1, 0.1) m`;
* interpolation: 5 nearest neighbours, inverse distance squared (`power = 2`),
  using a `scipy.spatial.cKDTree` over the mesh nodes;
* the cylinder interior is filled with zeros and excluded from every metric.

```bash
python scripts/prepare_data.py \
    --data /path/to/fluent/ascii/exports \
    --out  /path/to/output \
    --cyl-x 0.1 --cyl-y 0.1 \
    --D 0.01 --k 5 --ny 100 --nx 200 --max-frames 2000
```

The cost is roughly 80 ms per frame for a 45 500-node mesh, i.e. about 3 minutes
for 2000 frames.

### Output files

| File | Content |
|---|---|
| `fields.npy` | `(n_frames, 100, 200, 4)` float32, channels `U, V, P, |vorticity|` |
| `grid.npz` | `X`, `Y` `(100, 200)`; `x_1d` `(200,)`; `y_1d` `(100,)`; `cylinder_mask` `(100, 200)` bool, `True` inside the cylinder; `valid_mask` `(100, 200)` bool, `True` in the fluid |
| `meta.json` | geometry, time step, interpolation settings, split boundaries, source description |

The grid spacing of the `100 x 200` window above is 0.575 mm in `x` and 0.400 mm
in `y`. The number of fluid cells is 19 664.

---

## 4. Splits and normalisation

The 2000 frames are split by index, contiguously in time:

| Split | Frames | Index range |
|---|---|---|
| train | 1400 | `[0, 1400)` |
| validation | 300 | `[1400, 1700)` |
| test | 289 | `[1700, 1989)` |

The remaining frames are held out so that the evaluation set contains no frame
that appeared in training.

Input and target are normalised with the mean and standard deviation of the
**training** split only, computed per velocity component over the whole grid.
The same statistics are applied when evaluating and when rolling out.

If a dataset with fewer than 1989 frames is loaded, the split boundaries are
scaled proportionally to the number of frames. This makes the pipeline usable
with short datasets; the published boundaries above are used unchanged for a
2000-frame dataset.

---

## 5. Sample dataset

`sample/` holds a small **synthetic** dataset used only to exercise the
pipeline: it is not a physical solution and no metric computed on it is
meaningful.

| Property | Value |
|---|---|
| Frames | 40 |
| Grid | `100 x 200`, window `x [0.085, 0.200] m`, `y [0.080, 0.120] m` |
| Cylinder centre | `(0.1, 0.1) m`, `R = 0.005 m` |
| Stored as | `fields.npz`, float16, array `fields` |
| Vorticity | signed `omega_z = dv/dx - du/dy` (the synthetic generator can compute the sign; the Fluent export cannot) |

| File | Size | MD5 |
|---|---|---|
| `fields.npz` | 4 900 429 B | `1dfcc875b8026f1ca5734b50dfaa8384` |
| `grid.npz` | 7 607 B | `c03bbcac94cf3ea13a37e33c5fe10c8e` |
| `meta.json` | 527 B | `588390438d62d230a1589cec33f8698d` |

Regenerate it with

```bash
python scripts/make_sample_data.py --out data/sample --frames 40 --seed 0 --compress --dtype float16
```

The test suite unpacks `fields.npz` into a temporary `fields.npy` and copies
`grid.npz` next to it, because the dataset reader expects the unpacked layout.
