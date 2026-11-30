import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sacfnet.data import SparseSeqDataset
from sacfnet.loss import SACFNetLoss
from sacfnet.model import SACFNet
from sacfnet.train import main as train_main

SAMPLE = os.path.join(ROOT, 'data', 'sample')


def materialize_sample(dest):
    os.makedirs(dest, exist_ok=True)
    npz = np.load(os.path.join(SAMPLE, 'fields.npz'))
    np.save(os.path.join(dest, 'fields.npy'), npz['fields'])
    shutil.copy(os.path.join(SAMPLE, 'grid.npz'), os.path.join(dest, 'grid.npz'))
    return dest


def test_model_shapes():
    model = SACFNet()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 2856228, n_params
    x = torch.randn(2, 10, 2, 100, 200)
    out = model(x)
    assert tuple(out['u'].shape) == (2, 100, 200)
    assert tuple(out['v'].shape) == (2, 100, 200)
    out['u'].sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_dataset_shapes():
    tmp = materialize_sample(tempfile.mkdtemp(prefix='sacfnet_sample_'))
    try:
        for k in (1, 4):
            ds = SparseSeqDataset(tmp, seq_len=4, sparse_k=k, split='test', seed=42)
            X, sensors, positions, sensor_mask, target, cyl = ds[0]
            assert tuple(X.shape) == (4, 2, 100, 200)
            assert tuple(target.shape) == (2, 100, 200)
            assert tuple(cyl.shape) == (100, 200)
            assert sensors.shape[1] == ds.n_sensors
            assert positions.shape == sensors.shape
            assert sensor_mask.shape == sensors.shape[:2]
            assert float(sensor_mask.sum()) == 4 * ds.n_sensors
            if k == 1:
                assert ds.n_sensors == 19664
            else:
                assert ds.n_sensors == 19664 // (k * k)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_loss():
    criterion = SACFNetLoss(alpha=0.85)
    B = 2
    pred_u = torch.randn(B, 100, 200, requires_grad=True)
    pred_v = torch.randn(B, 100, 200, requires_grad=True)
    pred = {'u': pred_u, 'v': pred_v}
    target = torch.randn(B, 2, 100, 200) * 0.5
    cyl = torch.ones(B, 100, 200)
    cyl[:, 40:60, 80:120] = 0.0
    losses = criterion(pred, target, cyl)
    for key in ('u_loss', 'v_loss', 'total'):
        assert torch.isfinite(losses[key]).all(), key
    losses['total'].backward()
    assert pred_u.grad is not None
    assert torch.isfinite(pred_u.grad).all()
    assert pred_v.grad is not None
    assert torch.isfinite(pred_v.grad).all()


def test_train_one_epoch():
    tmp = materialize_sample(tempfile.mkdtemp(prefix='sacfnet_train_'))
    save_dir = os.path.join(tmp, 'run')
    try:
        train_main(['--data-root', tmp,
                    '--save-dir', save_dir,
                    '--sparse-k', '2',
                    '--seq-len', '4',
                    '--batch-size', '4',
                    '--epochs', '1',
                    '--patience', '50',
                    '--device', 'cpu'])
        assert os.path.exists(os.path.join(save_dir, 'best.pt'))
        assert os.path.exists(os.path.join(save_dir, 'history.json'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS %s' % name)
            except Exception as exc:
                failures += 1
                print('FAIL %s: %s' % (name, exc))
    print('\n%s' % ('all tests passed' if failures == 0 else '%d test(s) failed' % failures))
    sys.exit(1 if failures else 0)
