import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SparseSeqDataset
from .model import SACFNet

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def test_collate(batch):
    X = torch.stack([b[0] for b in batch], dim=0)
    target = torch.stack([b[4] for b in batch], dim=0)
    cm = torch.stack([b[5] for b in batch], dim=0)
    return X, target, cm


def stats(a):
    arr = np.asarray(a, dtype=np.float64)
    return {'mean': float(arr.mean()), 'std': float(arr.std()),
            'median': float(np.median(arr)), 'min': float(arr.min()),
            'max': float(arr.max())}


@torch.no_grad()
def eval_one(model, test_ds, mean_uv, std_uv, device):
    loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0,
                        collate_fn=test_collate)
    u_z, v_z, u_p, v_p = [], [], [], []
    for X, target, cm in loader:
        X = X.to(device)
        target = target.to(device)
        cm = cm.to(device).float()
        if cm.dim() == 3:
            cm = cm.unsqueeze(1)
        pred = model(X)
        u_pred = pred['u'].unsqueeze(1) if pred['u'].dim() == 3 else pred['u']
        v_pred = pred['v'].unsqueeze(1) if pred['v'].dim() == 3 else pred['v']
        u_tgt = target[:, 0].unsqueeze(1)
        v_tgt = target[:, 1].unsqueeze(1)
        mf = cm.float()

        u_dz = (u_pred - u_tgt) * mf
        v_dz = (v_pred - v_tgt) * mf
        u_z += (100.0 * torch.norm(u_dz.reshape(u_dz.size(0), -1), dim=1) /
                (torch.norm((u_tgt * mf).reshape(u_tgt.size(0), -1), dim=1) + 1e-8)).cpu().tolist()
        v_z += (100.0 * torch.norm(v_dz.reshape(v_dz.size(0), -1), dim=1) /
                (torch.norm((v_tgt * mf).reshape(v_tgt.size(0), -1), dim=1) + 1e-8)).cpu().tolist()

        u_pred_p = u_pred * std_uv[0] + mean_uv[0]
        v_pred_p = v_pred * std_uv[1] + mean_uv[1]
        u_tgt_p = u_tgt * std_uv[0] + mean_uv[0]
        v_tgt_p = v_tgt * std_uv[1] + mean_uv[1]
        u_dp = (u_pred_p - u_tgt_p) * mf
        v_dp = (v_pred_p - v_tgt_p) * mf
        u_p += (100.0 * torch.norm(u_dp.reshape(u_dp.size(0), -1), dim=1) /
                (torch.norm((u_tgt_p * mf).reshape(u_tgt_p.size(0), -1), dim=1) + 1e-8)).cpu().tolist()
        v_p += (100.0 * torch.norm(v_dp.reshape(v_dp.size(0), -1), dim=1) /
                (torch.norm((v_tgt_p * mf).reshape(v_tgt_p.size(0), -1), dim=1) + 1e-8)).cpu().tolist()

    return {'n_frames': len(u_z),
            'zscore': {'U': stats(u_z), 'V': stats(v_z)},
            'physical': {'U': stats(u_p), 'V': stats(v_p)}}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='sacfnet.eval')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--sparse-k', type=int, default=1)
    p.add_argument('--seq-len', type=int, default=10)
    p.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    t_start = time.time()

    test_ds = SparseSeqDataset(args.data_root, seq_len=args.seq_len,
                               sparse_k=args.sparse_k, split=args.split, seed=args.seed)
    mean_uv = test_ds.mean.reshape(-1).astype(np.float32)
    std_uv = test_ds.std.reshape(-1).astype(np.float32)
    n_sensors = test_ds.n_sensors
    n_valid = int(test_ds._valid_idx_pool.shape[0])

    model = SACFNet(start_dim=8, d_hidden=128, in_channels=2, out_channels=2).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    m = eval_one(model, test_ds, mean_uv, std_uv, device)

    out = {
        '_meta': {
            'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'evaluator': 'sacfnet.eval',
            'device': device,
            'torch': torch.__version__,
            'rule': 'masked relL2_pct, per frame then mean, U and V reported '
                    'separately; z-space and physical (m/s) reported.',
            'ckpt': os.path.abspath(args.ckpt),
            'data_root': os.path.abspath(args.data_root),
            'sparse_k': args.sparse_k,
            'split': args.split,
            'seq_len': args.seq_len,
            'seed': args.seed,
            'runtime_sec': round(time.time() - t_start, 1),
        },
        'result': {
            'status': 'OK',
            'n_params': n_params,
            'best_val': float(ck.get('best_val', -1)),
            'best_epoch': int(ck.get('best_epoch', -1)),
            'n_sensors': n_sensors,
            'n_valid': n_valid,
            'obs_ratio_pct': 100.0 * n_sensors / n_valid,
            **m,
        },
    }

    print('n_frames=%d  n_sensors=%d/%d (%.2f%%)'
          % (m['n_frames'], n_sensors, n_valid, 100.0 * n_sensors / n_valid))
    print('physical  U=%.3f%%  V=%.3f%%'
          % (m['physical']['U']['mean'], m['physical']['V']['mean']))
    print('zscore    U=%.3f%%  V=%.3f%%'
          % (m['zscore']['U']['mean'], m['zscore']['V']['mean']))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print('saved -> %s' % args.out)


if __name__ == '__main__':
    main()
