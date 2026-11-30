import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from .data import SparseSeqDataset
from .model import SACFNet

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

D_CYL = 0.01
SEQ = 10
NY, NX = 100, 200

DT = {100: 0.03, 3900: 0.001, 20000: 0.00025}
UINF = {100: 0.01, 3900: 0.39, 20000: 2.00}
ST = {100: 0.165, 3900: 0.239, 20000: 0.240}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='sacfnet.rollout')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--re', type=int, required=True, choices=[100, 3900, 20000])
    p.add_argument('--sparse-k', type=int, required=True, choices=[1, 2, 4, 8, 16])
    p.add_argument('--horizons', type=int, nargs='+', default=[100, 200, 400])
    p.add_argument('--t0-start', type=int, default=1400)
    p.add_argument('--last-frame', type=int, default=1988)
    p.add_argument('--n-start', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    t_start = time.time()

    ds = SparseSeqDataset(args.data_root, seq_len=SEQ, sparse_k=args.sparse_k,
                          split='test', seed=args.seed)
    n_frames = int(ds.fields.shape[0])
    last_frame = min(args.last_frame, n_frames - 1)
    if args.t0_start < SEQ:
        raise SystemExit('--t0-start must be >= seq_len (%d)' % SEQ)
    if last_frame - args.t0_start < 1:
        raise SystemExit('no rollout room: dataset has %d frames, '
                         '--last-frame=%d, --t0-start=%d'
                         % (n_frames, args.last_frame, args.t0_start))
    mu = np.asarray(ds.mean).reshape(-1)[:2].astype(np.float32)
    sd = np.asarray(ds.std).reshape(-1)[:2].astype(np.float32)
    mask_2d = np.zeros((NY, NX), dtype=np.float32)
    mask_2d[ds._fixed_sensor_idx[:, 0], ds._fixed_sensor_idx[:, 1]] = 1.0

    model = SACFNet(start_dim=8, d_hidden=128, in_channels=2, out_channels=2).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()

    root = args.data_root
    g = np.load(os.path.join(root, 'grid.npz'))
    keep = ~g['cylinder_mask'].astype(bool)
    fpc = (D_CYL / (ST[args.re] * UINF[args.re])) / DT[args.re]

    results = {}
    for H in args.horizons:
        t_hi = last_frame - H
        starts = list(range(args.t0_start, t_hi + 1, 10))[:args.n_start]
        if not starts:
            print('H=%d: no start point' % H, flush=True)
            continue
        M = len(starts)
        lo, hi = min(starts) - SEQ, max(starts) + H
        blk = np.asarray(np.load(os.path.join(root, 'fields.npy'), mmap_mode='r')
                         [lo:hi + 1])[:, :, :, :2].astype(np.float32)
        off = lo
        base = np.stack([np.arange(t0 - SEQ, t0) for t0 in starts])
        win = blk[base - off]
        pred_cell = np.zeros((M, H, int(keep.sum()), 2), dtype=np.float32)
        m5_ = mu.reshape(1, 1, 1, 1, -1)
        s5_ = sd.reshape(1, 1, 1, 1, -1)
        mk = mask_2d.reshape(1, 1, NY, NX, 1)
        t0w = time.time()
        with torch.no_grad():
            for step in range(1, H + 1):
                x = (win - m5_) / s5_ * mk
                xt = torch.from_numpy(
                    np.ascontiguousarray(x.transpose(0, 1, 4, 2, 3))).to(dev)
                o = model(xt.reshape(M, SEQ, 2, NY, NX))
                p = torch.stack([o['u'], o['v']], 1).float().cpu().numpy()
                p = p[:, :2] * sd.reshape(1, 2, 1, 1) + mu.reshape(1, 2, 1, 1)
                p5 = np.ascontiguousarray(p.transpose(0, 2, 3, 1))
                pred_cell[:, step - 1] = p5[:, keep]
                full = np.zeros((M, NY, NX, 2), dtype=np.float32)
                full[:, :, :, :2] = p5
                win = np.concatenate([win[:, 1:], full[:, None]], axis=1)
        wall = time.time() - t0w

        eU = np.empty((M, H))
        eV = np.empty((M, H))
        for mi, st0 in enumerate(starts):
            for step in range(1, H + 1):
                tg = blk[st0 + step - 1 - off][keep]
                pr = pred_cell[mi, step - 1]
                eU[mi, step - 1] = 100.0 * np.linalg.norm(tg[:, 0] - pr[:, 0]) / max(
                    np.linalg.norm(tg[:, 0]), 1e-12)
                eV[mi, step - 1] = 100.0 * np.linalg.norm(tg[:, 1] - pr[:, 1]) / max(
                    np.linalg.norm(tg[:, 1]), 1e-12)

        results[str(H)] = dict(
            starts=starts, n_start=M, cycles_covered=H / fpc, frames_per_period=fpc,
            terminal_U_per_start=[float(v) for v in eU[:, -1]],
            terminal_V_per_start=[float(v) for v in eV[:, -1]],
            relL2_U_median=[float(v) for v in np.median(eU, axis=0)],
            relL2_V_median=[float(v) for v in np.median(eV, axis=0)],
            relL2_U_q1=[float(v) for v in np.percentile(eU, 25, axis=0)],
            relL2_U_q3=[float(v) for v in np.percentile(eU, 75, axis=0)],
            relL2_V_q1=[float(v) for v in np.percentile(eV, 25, axis=0)],
            relL2_V_q3=[float(v) for v in np.percentile(eV, 75, axis=0)],
            cumulative_RMSE_U_pct=float(np.sqrt((eU ** 2).mean())),
            cumulative_RMSE_V_pct=float(np.sqrt((eV ** 2).mean())),
            wall_sec=round(wall, 1))
        print('H=%d  terminal U(median)=%.3f%%  V(median)=%.3f%%  %.1fs'
              % (H, results[str(H)]['relL2_U_median'][-1],
                 results[str(H)]['relL2_V_median'][-1], wall), flush=True)

    out = {
        '_meta': {
            'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'evaluator': 'sacfnet.rollout',
            'protocol': 'pure autoregressive closed-loop rollout; truth enters only at '
                        'step 0; step h is scored against frame t0 + h - 1; '
                        't0 = 1400..(1988-H) stride 10; fixed evaluation sensor layout '
                        'with seed %d.' % args.seed,
            'metric': 'relL2_pct = 100 * ||pred - true||_2 / ||true||_2 on the fluid '
                      'domain, per step, U and V separately',
            'ckpt': os.path.abspath(args.ckpt),
            'data_root': os.path.abspath(args.data_root),
            're': args.re,
            'sparse_k': args.sparse_k,
            'torch': torch.__version__,
            'runtime_sec': round(time.time() - t_start, 1),
        },
        'horizons': results,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print('saved -> %s' % args.out)


if __name__ == '__main__':
    main()
