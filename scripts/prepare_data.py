import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

D_REF = 0.01
K_REF = 5
NY_REF = 100
NX_REF = 200
WIN_D_REF = {'xmin': -1.5, 'xmax': 10.0, 'ymin': -2.0, 'ymax': 2.0}
REF_FRAMES = 2000


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='prepare_data')
    p.add_argument('--data', type=str, required=True,
                   help='directory holding the Fluent ASCII exports, one file per '
                        'time step, named <case_id>-<iter>')
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--ny', type=int, default=NY_REF)
    p.add_argument('--nx', type=int, default=NX_REF)
    p.add_argument('--k', type=int, default=K_REF)
    p.add_argument('--D', type=float, default=D_REF)
    p.add_argument('--cyl-x', type=float, default=0.0)
    p.add_argument('--cyl-y', type=float, default=0.0)
    p.add_argument('--max-frames', type=int, default=2000)
    p.add_argument('--prefix', type=str, default='fluent-')
    return p.parse_args(argv)


def discover(data_dir, prefix):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise SystemExit('data directory not found: %s' % data_dir)
    entries = []
    for f in sorted(data_dir.iterdir()):
        if not f.is_file():
            continue
        stem = f.stem
        if prefix and not stem.startswith(prefix):
            continue
        tail = stem.rsplit('-', 1)[-1]
        if not tail.isdigit():
            continue
        entries.append((int(tail), f))
    if not entries:
        raise SystemExit('no files matching <%s*>-<iter> found in %s' % (prefix, data_dir))
    entries.sort()
    return entries


def main(argv=None):
    args = parse_args(argv)
    entries = discover(args.data, args.prefix)
    if args.max_frames:
        entries = entries[:args.max_frames]
    n_frames = len(entries)
    iter_start = entries[0][0]
    iter_end = entries[-1][0]
    dt_iter = (entries[1][0] - entries[0][0]) if n_frames > 1 else 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    D = args.D
    R = D / 2.0
    win = {'xmin': args.cyl_x + WIN_D_REF['xmin'] * D,
           'xmax': args.cyl_x + WIN_D_REF['xmax'] * D,
           'ymin': args.cyl_y + WIN_D_REF['ymin'] * D,
           'ymax': args.cyl_y + WIN_D_REF['ymax'] * D}
    NY, NX = args.ny, args.nx

    print('case: %d frames, iter %d..%d, dt_iter=%d' % (n_frames, iter_start, iter_end, dt_iter))
    print('window: x [%.4f, %.4f]  y [%.4f, %.4f] m' % (win['xmin'], win['xmax'], win['ymin'], win['ymax']))
    print('cylinder centre (%.4f, %.4f), R=%.4f' % (args.cyl_x, args.cyl_y, R))

    with open(entries[0][1], 'r', encoding='latin-1') as f:
        f.readline()
    data0 = np.loadtxt(entries[0][1], skiprows=1)
    if data0.shape[1] != 7:
        raise SystemExit('expected 7 columns (nodenumber x y total-pressure '
                         'x-velocity y-velocity vorticity-mag), got %d'
                         % data0.shape[1])
    n_nodes = data0.shape[0]
    x_all = data0[:, 1]
    y_all = data0[:, 2]
    print('nodes: %d, x [%.4f, %.4f], y [%.4f, %.4f]'
          % (n_nodes, x_all.min(), x_all.max(), y_all.min(), y_all.max()))

    xg = np.linspace(win['xmin'], win['xmax'], NX)
    yg = np.linspace(win['ymin'], win['ymax'], NY)
    X, Y = np.meshgrid(xg, yg)
    grid_pts = np.column_stack([X.ravel(), Y.ravel()])
    cyl_mask_grid = np.sqrt((X - args.cyl_x) ** 2 + (Y - args.cyl_y) ** 2) < R
    valid_grid = ~cyl_mask_grid

    tree = cKDTree(np.column_stack([x_all, y_all]))
    t_tree = time.time()
    dists, idxs = tree.query(grid_pts, k=args.k)
    dists = np.where(dists < 1e-12, 1e-12, dists)
    weights = 1.0 / dists ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    print('neighbours: k=%d in %.2fs' % (args.k, time.time() - t_tree))

    def idw(values_at_nodes):
        return (values_at_nodes[idxs] * weights).sum(axis=1)

    fields_path = out_dir / 'fields.npy'
    fields = np.lib.format.open_memmap(fields_path, mode='w+', dtype=np.float32,
                                       shape=(n_frames, NY, NX, 4))
    t_total = time.time()
    for i, (_n_iter, fpath) in enumerate(entries):
        t1 = time.time()
        data = np.loadtxt(fpath, skiprows=1, usecols=(3, 4, 5, 6))
        p_g = idw(data[:, 0]).reshape(NY, NX)
        u_g = idw(data[:, 1]).reshape(NY, NX)
        v_g = idw(data[:, 2]).reshape(NY, NX)
        w_g = idw(data[:, 3]).reshape(NY, NX)
        for arr in (u_g, v_g, p_g, w_g):
            arr[cyl_mask_grid] = 0.0
        fields[i, :, :, 0] = u_g
        fields[i, :, :, 1] = v_g
        fields[i, :, :, 2] = p_g
        fields[i, :, :, 3] = w_g
        if (i + 1) % 50 == 0 or i < 5:
            print('  [%4d/%d] %.0f ms/frame' % (i + 1, n_frames, (time.time() - t1) * 1000),
                  flush=True)
    fields.flush()
    del fields
    print('interpolation done in %.1f min' % ((time.time() - t_total) / 60.0))

    np.savez_compressed(
        out_dir / 'grid.npz',
        X=X, Y=Y, x_1d=xg, y_1d=yg,
        cylinder_mask=cyl_mask_grid,
        in_window_mask=np.ones_like(cyl_mask_grid),
        valid_mask=valid_grid)

    meta = {
        'n_frames': n_frames,
        'grid_shape': [NY, NX],
        'fields_shape': [n_frames, NY, NX, 4],
        'fields_dtype': 'float32',
        'channels': {'0': 'U_x (m/s)', '1': 'V_y (m/s)', '2': 'P (Pa)',
                     '3': 'vorticity-mag (1/s)'},
        'masks': {
            'cylinder_mask': 'grid.npz[\'cylinder_mask\'], (NY, NX) bool, True inside the cylinder',
            'valid_mask': 'grid.npz[\'valid_mask\'], (NY, NX) bool, True outside the cylinder',
        },
        'geometry': {
            'D_m': D,
            'R_m': R,
            'window_m': [win['xmin'], win['xmax'], win['ymin'], win['ymax']],
            'grid_spacing_mm': [(win['xmax'] - win['xmin']) / NX * 1000.0,
                                (win['ymax'] - win['ymin']) / NY * 1000.0],
        },
        'time': {'iter_start': iter_start, 'iter_end': iter_end,
                 'n_frames': n_frames, 'dt_iter': dt_iter},
        'interpolation': {'method': 'inverse distance weighting',
                          'k_neighbours': args.k,
                          'power': 2,
                          'source_nodes': int(n_nodes)},
        'n_valid_grid': int(valid_grid.sum()),
        'reference': {'reference_frames': REF_FRAMES,
                      'train_frames': [0, 1400],
                      'val_frames': [1400, 1700],
                      'test_frames': [1700, 1989]},
    }
    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print('written -> %s' % out_dir)


if __name__ == '__main__':
    main()
