import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PYTHON = sys.executable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='train_grid')
    p.add_argument('--data-root', type=str, required=True,
                   help='data root template, {re} is replaced by the Reynolds number')
    p.add_argument('--out-dir', type=str, required=True)
    p.add_argument('--res', type=int, nargs='+', default=[100, 3900, 20000])
    p.add_argument('--ks', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seq-len', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--alpha', type=float, default=0.85)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--concurrency', type=int, default=3)
    p.add_argument('--skip-existing', action='store_true')
    return p.parse_args(argv)


def run_one(args, re_n, k):
    tag = 'dense' if k == 1 else 'sparse_sk%d' % k
    save_dir = os.path.join(args.out_dir, 'R%d_%s' % (re_n, tag))
    os.makedirs(save_dir, exist_ok=True)
    cmd = [PYTHON, '-m', 'sacfnet.train',
           '--data-root', args.data_root.format(re=re_n),
           '--save-dir', save_dir,
           '--sparse-k', str(k),
           '--seq-len', str(args.seq_len),
           '--batch-size', str(args.batch_size),
           '--epochs', str(args.epochs),
           '--patience', str(args.patience),
           '--lr', str(args.lr),
           '--weight-decay', str(args.weight_decay),
           '--alpha', str(args.alpha),
           '--seed', str(args.seed)]
    if k != 1:
        init = os.path.join(args.out_dir, 'R%d_dense' % re_n, 'best.pt')
        if os.path.exists(init):
            cmd += ['--init-ckpt', init]
        else:
            print('  [warn] dense init missing for R%d k=%d: %s' % (re_n, k, init))
    t0 = time.time()
    print('[R=%d k=%d] start' % (re_n, k), flush=True)
    r = subprocess.run(cmd, cwd=REPO_ROOT)
    ok = r.returncode == 0
    print('[R=%d k=%d] %s  %.1f min' % (re_n, k, 'OK' if ok else 'FAIL exit=%d' % r.returncode,
                                        (time.time() - t0) / 60.0), flush=True)
    return dict(re=re_n, k=k, ok=ok, exit_code=r.returncode, save_dir=save_dir)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    dense_jobs = [(re_n, 1) for re_n in args.res]
    sparse_jobs = [(re_n, k) for re_n in args.res for k in args.ks if k != 1]

    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(run_one, args, re_n, k) for re_n, k in dense_jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
    for re_n in args.res:
        dense_ckpt = os.path.join(args.out_dir, 'R%d_dense' % re_n, 'best.pt')
        if not os.path.exists(dense_ckpt):
            print('  [warn] dense checkpoint missing for R%d: %s' % (re_n, dense_ckpt))
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(run_one, args, re_n, k) for re_n, k in sparse_jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    summary = []
    for rec in sorted(results, key=lambda d: (d['re'], d['k'])):
        bp = os.path.join(rec['save_dir'], 'best.pt')
        if os.path.exists(bp):
            import torch
            ck = torch.load(bp, map_location='cpu', weights_only=False)
            rec['best_val'] = float(ck.get('best_val', float('nan')))
            rec['best_epoch'] = int(ck.get('best_epoch', -1))
        summary.append(rec)
        print('R=%-6d k=%-3d %-6s best_val=%s ep=%s'
              % (rec['re'], rec['k'], 'OK' if rec['ok'] else 'FAIL',
                 ('%.6e' % rec['best_val']) if 'best_val' in rec else 'N/A',
                 rec.get('best_epoch')), flush=True)
    out = os.path.join(args.out_dir, 'grid_summary.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('summary -> %s' % out)


if __name__ == '__main__':
    main()
