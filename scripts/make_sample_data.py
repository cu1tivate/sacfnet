import argparse
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

D = 0.01
R = D / 2.0
NY, NX = 100, 200
WIN = {'xmin': 0.085, 'xmax': 0.200, 'ymin': 0.080, 'ymax': 0.120}
CYL_X, CYL_Y = 0.1, 0.1


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='make_sample_data')
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--frames', type=int, default=40)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--compress', action='store_true')
    p.add_argument('--dtype', type=str, default='float32', choices=['float32', 'float16'])
    return p.parse_args(argv)


def synthetic_fields(n_frames, seed):
    rng = np.random.default_rng(seed)
    xg = np.linspace(WIN['xmin'], WIN['xmax'], NX)
    yg = np.linspace(WIN['ymin'], WIN['ymax'], NY)
    X, Y = np.meshgrid(xg, yg)
    u_inf = 0.01
    dx = (WIN['xmax'] - WIN['xmin']) / (NX - 1)
    dy = (WIN['ymax'] - WIN['ymin']) / (NY - 1)
    phase = 2.0 * np.pi * (X - CYL_X) / (20.0 * D)
    envelope = np.exp(-((Y - CYL_Y) ** 2) / (2.0 * (1.5 * D) ** 2))
    fields = np.zeros((n_frames, NY, NX, 4), dtype=np.float32)
    for i in range(n_frames):
        t = i * 0.03
        vortex = 0.01 * np.sin(phase - 8.0 * t) * envelope
        u = u_inf * (1.0 + 0.05 * np.sin(2.0 * np.pi * (X - CYL_X) / (8.0 * D) - 2.0 * t))
        v = vortex + 0.0005 * np.sin(3.0 * np.pi * (Y - CYL_Y) / (3.0 * D) - 5.0 * t)
        p = 1000.0 * (u - u_inf) + 5.0 * np.sin(phase - 8.0 * t) * envelope
        dv_dx = np.gradient(v, dx, axis=1)
        du_dy = np.gradient(u, dy, axis=0)
        w = dv_dx - du_dy
        fields[i, :, :, 0] = u.astype(np.float32)
        fields[i, :, :, 1] = v.astype(np.float32)
        fields[i, :, :, 2] = p.astype(np.float32)
        fields[i, :, :, 3] = w.astype(np.float32)
    return fields, X, Y, xg, yg


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    fields, X, Y, xg, yg = synthetic_fields(args.frames, args.seed)
    cyl_mask = np.sqrt((X - CYL_X) ** 2 + (Y - CYL_Y) ** 2) < R
    for i in range(fields.shape[0]):
        for c in range(4):
            fields[i, :, :, c][cyl_mask] = 0.0

    if args.compress:
        np.savez_compressed(os.path.join(args.out, 'fields.npz'),
                            fields=fields.astype(args.dtype))
    else:
        np.save(os.path.join(args.out, 'fields.npy'), fields)
    np.savez_compressed(
        os.path.join(args.out, 'grid.npz'),
        X=X, Y=Y, x_1d=xg, y_1d=yg,
        cylinder_mask=cyl_mask,
        in_window_mask=np.ones_like(cyl_mask),
        valid_mask=~cyl_mask)
    meta = {
        'kind': 'synthetic sample',
        'purpose': 'pipeline smoke test only, not a physical solution',
        'n_frames': int(args.frames),
        'grid_shape': [NY, NX],
        'fields_shape': [int(args.frames), NY, NX, 4],
        'fields_dtype': args.dtype,
        'channels': {'0': 'U_x (m/s)', '1': 'V_y (m/s)', '2': 'P (Pa)',
                     '3': 'vorticity_z (1/s)'},
        'geometry': {'D_m': D, 'R_m': R, 'window_m': [WIN['xmin'], WIN['xmax'],
                                                     WIN['ymin'], WIN['ymax']]},
        'seed': args.seed,
    }
    with open(os.path.join(args.out, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print('sample written -> %s (%d frames)' % (args.out, args.frames))


if __name__ == '__main__':
    main()
