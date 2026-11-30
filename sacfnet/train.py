import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .data import SparseSeqDataset
from .loss import SACFNetLoss
from .model import SACFNet

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sparse_collate_fn(batch):
    B = len(batch)
    X = torch.stack([b[0] for b in batch], dim=0)
    target = torch.stack([b[4] for b in batch], dim=0)
    cylinder_mask = torch.stack([b[5] for b in batch], dim=0)
    N_s_max = max(b[1].shape[1] for b in batch)
    T = batch[0][1].shape[0]
    sensors = torch.zeros(B, T, N_s_max, 2)
    positions = torch.zeros(B, T, N_s_max, 2)
    sensor_mask = torch.zeros(B, T, N_s_max)
    for i, b in enumerate(batch):
        n = b[1].shape[1]
        sensors[i, :, :n] = b[1]
        positions[i, :, :n] = b[2]
        sensor_mask[i, :, :n] = b[3]
    return X, sensors, positions, sensor_mask, target, cylinder_mask


def compute_eval_metrics(pred, target, mask):
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask_f = mask.float()
    n_valid = mask_f.sum().clamp(min=1.0)
    diff = (pred - target) * mask_f
    target_masked = target * mask_f
    mse = ((pred - target) ** 2 * mask_f).sum() / n_valid
    rmse = torch.sqrt(mse)
    rel_l2_pct = 100.0 * torch.norm(diff) / (torch.norm(target_masked) + 1e-8)
    mae = ((pred - target).abs() * mask_f).sum() / n_valid
    return {'rmse': float(rmse.item()),
            'relL2_pct': float(rel_l2_pct.item()),
            'mae': float(mae.item())}


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, log_every=50):
    model.train()
    total_loss = 0.0
    n_batches = 0
    t0 = time.time()
    for i, batch in enumerate(loader):
        X, sensors, positions, sensor_mask, target, cylinder_mask = batch
        X = X.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        cylinder_mask = cylinder_mask.to(device, non_blocking=True)
        optimizer.zero_grad()
        pred = model(X)
        losses = criterion(pred, target, cylinder_mask)
        loss = losses['total']
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        if (i + 1) % log_every == 0:
            print('  [ep%d batch %d/%d] loss=%.6f elapsed=%.1fs'
                  % (epoch, i + 1, len(loader), loss.item(), time.time() - t0), flush=True)
    return total_loss / n_batches


@torch.no_grad()
def eval_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_u_pct = 0.0
    total_v_pct = 0.0
    n_batches = 0
    for X, sensors, positions, sensor_mask, target, cylinder_mask in loader:
        X = X.to(device)
        target = target.to(device)
        cylinder_mask = cylinder_mask.to(device)
        pred = model(X)
        losses = criterion(pred, target, cylinder_mask)
        total_loss += losses['total'].item()
        pred_u = pred['u'].unsqueeze(1)
        pred_v = pred['v'].unsqueeze(1)
        tgt_u = target[:, 0].unsqueeze(1)
        tgt_v = target[:, 1].unsqueeze(1)
        if cylinder_mask.dim() == 3:
            cm = cylinder_mask.unsqueeze(1).float()
        else:
            cm = cylinder_mask.float()
        total_u_pct += compute_eval_metrics(pred_u, tgt_u, cm)['relL2_pct']
        total_v_pct += compute_eval_metrics(pred_v, tgt_v, cm)['relL2_pct']
        n_batches += 1
    return {'loss': total_loss / n_batches,
            'U_pct': total_u_pct / n_batches,
            'V_pct': total_v_pct / n_batches}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='sacfnet.train')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--save-dir', type=str, required=True)
    p.add_argument('--seq-len', type=int, default=10)
    p.add_argument('--sparse-k', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--alpha', type=float, default=0.85)
    p.add_argument('--d-hidden', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--init-ckpt', type=str, default=None)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, 'train.log')
    log_f = open(log_path, 'a', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + '\n')
        log_f.flush()

    log('')
    log('=== SACF-Net trainer ===')
    log('data_root: %s' % args.data_root)
    log('save_dir:  %s' % args.save_dir)
    log('seq_len=%d, sparse_k=%d, batch=%d' % (args.seq_len, args.sparse_k, args.batch_size))
    log('epochs=%d, lr=%g, wd=%g, seed=%d' % (args.epochs, args.lr, args.weight_decay, args.seed))
    log('alpha=%g, d_hidden=%d, patience=%d' % (args.alpha, args.d_hidden, args.patience))
    log('device: %s' % device)

    model = SACFNet(start_dim=8, d_hidden=args.d_hidden, in_channels=2, out_channels=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log('')
    log('[Model] SACFNet params=%d' % n_params)

    if args.init_ckpt is not None:
        if os.path.exists(args.init_ckpt):
            ckpt_data = torch.load(args.init_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_data['model'], strict=True)
            log('  [init] loaded from %s (best_val=%s)'
                % (args.init_ckpt, ckpt_data.get('best_val', '?')))
        else:
            log('  [init SKIP] %s not found, random init' % args.init_ckpt)

    train_ds = SparseSeqDataset(args.data_root, seq_len=args.seq_len,
                                 sparse_k=args.sparse_k, split='train', seed=args.seed)
    val_ds = SparseSeqDataset(args.data_root, seq_len=args.seq_len,
                               sparse_k=args.sparse_k, split='val', seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False,
                              collate_fn=sparse_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=False,
                             collate_fn=sparse_collate_fn)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = SACFNetLoss(alpha=args.alpha)

    best_val = float('inf')
    best_epoch = -1
    bad_epochs = 0
    history = []

    log('')
    log('[Train] starting from epoch 1/%d' % args.epochs)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        eval_metrics = eval_model(model, val_loader, criterion, device)
        val_loss = eval_metrics['loss']
        rel_u = eval_metrics['U_pct']
        rel_v = eval_metrics['V_pct']
        log('[Epoch %3d/%d] train=%.4f  val=%.4f  U%%=%.3f  V%%=%.3f  time=%.1fs'
            % (epoch, args.epochs, train_loss, val_loss, rel_u, rel_v, time.time() - t0))
        history.append({'epoch': epoch, 'train': train_loss, 'val': val_loss,
                        'U_pct': rel_u, 'V_pct': rel_v})
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save({'model': model.state_dict(), 'best_val': best_val,
                        'best_epoch': best_epoch, 'n_params': n_params,
                        'args': vars(args)},
                       os.path.join(args.save_dir, 'best.pt'))
            log('  + new best val=%.6e, saved best.pt' % best_val)
        else:
            bad_epochs += 1
            log('  no improve (%d/%d)' % (bad_epochs, args.patience))
            if bad_epochs >= args.patience:
                log('')
                log('[Early stop] patience=%d reached at epoch %d' % (args.patience, epoch))
                break

    log('')
    log('[Done] Best val=%.6e @ epoch %d' % (best_val, best_epoch))
    with open(os.path.join(args.save_dir, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    log('  history saved')


if __name__ == '__main__':
    main()
