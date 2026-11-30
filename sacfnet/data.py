import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


D = 0.01
R = D / 2
NY, NX = 100, 200
DX = 0.575e-3
DY = 0.404e-3
REF_FRAMES = 2000




WIN = {'xmin': 0.085, 'xmax': 0.200, 'ymin': 0.080, 'ymax': 0.120}


class SparseSeqDataset(Dataset):

    def __init__(self,
                 data_root,
                 seq_len=10,
                 sparse_k=4,
                 split='train',
                 train_end=1400,
                 val_end=1700,
                 test_end=1989,
                 cyl_x=None,  
                 cyl_y=None,  
                 seed=42):

        fields_path = Path(data_root) / 'fields.npy'
        if not fields_path.exists():
            raise FileNotFoundError(
                "fields.npy not found: %s; run scripts/prepare_data.py to generate it"
                % fields_path
            )
        full = np.load(fields_path)
        if full.ndim != 4 or tuple(full.shape[1:]) != (NY, NX, 4):
            raise ValueError(
                "fields.npy shape wrong: %s, expect (N, %d, %d, 4)" % (full.shape, NY, NX)
            )
        n_frames = int(full.shape[0])

        if n_frames >= test_end:
            bounds = (train_end, val_end, test_end)
        else:
            scale = n_frames / float(REF_FRAMES)
            bounds = (max(1, int(round(train_end * scale))),
                      max(2, int(round(val_end * scale))),
                      n_frames)

        self.fields = np.ascontiguousarray(full[:, :, :, :2], dtype=np.float32)
        del full


        train_data = self.fields[:bounds[0]]
        self.mean = train_data.mean(axis=(0, 1, 2), keepdims=True).reshape(1, 1, 2)
        self.std = train_data.std(axis=(0, 1, 2), keepdims=True).reshape(1, 1, 2) + 1e-8


        if split == 'train':
            self.start, self.end = 0, bounds[0]
        elif split == 'val':
            self.start, self.end = bounds[0], bounds[1]
        else:
            self.start, self.end = bounds[1], bounds[2]

        self.seq_len = seq_len
        self.sparse_k = sparse_k
        self.seed = seed  
        self.length = self.end - self.start - seq_len
        if self.length <= 0:
            raise ValueError(f"split {split} too short for seq_len={seq_len}")


        if cyl_x is None or cyl_y is None:
            grid_npz = Path(data_root) / 'grid.npz'
            if grid_npz.exists():
                g = np.load(grid_npz)
                cyl_mask_grid = g['cylinder_mask']  
                if cyl_x is None:
                    cyl_x = float(g['X'][cyl_mask_grid].mean())
                if cyl_y is None:
                    cyl_y = float(g['Y'][cyl_mask_grid].mean())


                self._local_win = {'xmin': float(g['X'].min()), 'xmax': float(g['X'].max()),
                                   'ymin': float(g['Y'].min()), 'ymax': float(g['Y'].max())}
                print("dataset: cylinder centre read from grid.npz: (%.4f, %.4f) m" % (cyl_x, cyl_y), flush=True)
            else:
                cyl_x = cyl_x if cyl_x is not None else 0.0
                cyl_y = cyl_y if cyl_y is not None else 0.0
                self._local_win = WIN
        else:
            self._local_win = WIN
        self.cyl_x = cyl_x
        self.cyl_y = cyl_y
        self.cylinder_mask = self._make_cylinder_mask(NY, NX)






        self._valid_idx_pool = np.argwhere(self.cylinder_mask > 0)  
        n_valid = self._valid_idx_pool.shape[0]

        if sparse_k == 1:
            self.n_sensors = n_valid  
        else:
            self.n_sensors = max(1, n_valid // (sparse_k ** 2))

        self._rng = np.random.default_rng(seed)
        self.split = split


        x_phys = np.linspace(self._local_win['xmin'], self._local_win['xmax'], NX)
        y_phys = np.linspace(self._local_win['ymin'], self._local_win['ymax'], NY)
        Y, X = np.meshgrid(y_phys, x_phys, indexing='ij')
        self.pos_grid = np.stack([X, Y], axis=-1).astype(np.float32)




        if split != 'train':
            fixed_rng = np.random.default_rng(0)  
            fixed_sample = fixed_rng.choice(
                n_valid, size=self.n_sensors, replace=False
            )
            self._fixed_sensor_idx = self._valid_idx_pool[fixed_sample]  
            self._fixed_sensor_pos = self.pos_grid[self._fixed_sensor_idx[:, 0],
                                                    self._fixed_sensor_idx[:, 1]]
        else:
            self._fixed_sensor_idx = None
            self._fixed_sensor_pos = None

        print("dataset: split=%s frames=[%d, %d) seq_len=%d sparse_k=%d "
              "n_sensors=%d n_valid=%d obs_ratio=1/%d cyl=(%.4f, %.4f) R=%s"
              % (split, self.start, self.end, seq_len, sparse_k, self.n_sensors,
                 n_valid, sparse_k * sparse_k, cyl_x, cyl_y, R), flush=True)

    def _make_cylinder_mask(self, NY, NX):

        x = np.linspace(self._local_win['xmin'], self._local_win['xmax'], NX)
        y = np.linspace(self._local_win['ymin'], self._local_win['ymax'], NY)
        X, Y = np.meshgrid(x, y)
        dist = np.sqrt((X - self.cyl_x) ** 2 + (Y - self.cyl_y) ** 2)
        return (dist >= R).astype(np.float32)

    def _sample_sensor_indices(self, frame_i: int) -> np.ndarray:
        if self.sparse_k == 1:
            return np.arange(len(self._valid_idx_pool))
        rng = np.random.default_rng(self.seed + frame_i)
        return rng.choice(
            len(self._valid_idx_pool),
            size=self.n_sensors,
            replace=False,
        )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        t = self.start + idx + self.seq_len
        X = self.fields[t - self.seq_len:t]  
        target = self.fields[t]

        if self.split == 'train':


            sampled_flat = self._sample_sensor_indices(t)  
            idx_k = self._valid_idx_pool[sampled_flat]      
            pos_k = self.pos_grid[idx_k[:, 0], idx_k[:, 1]]  
        else:
            idx_k = self._fixed_sensor_idx
            pos_k = self._fixed_sensor_pos
        N_s = idx_k.shape[0]  


        X_norm = (X - self.mean) / self.std  
        mask_2d = np.zeros((NY, NX), dtype=np.float32)
        mask_2d[idx_k[:, 0], idx_k[:, 1]] = 1.0
        mask_3d = mask_2d[:, :, None]
        X_sparse = X_norm * mask_3d



        sensors_padded = np.zeros((self.seq_len, N_s, 2), dtype=np.float32)
        positions_padded = np.zeros((self.seq_len, N_s, 2), dtype=np.float32)
        sensor_mask_padded = np.ones((self.seq_len, N_s), dtype=np.float32)
        for k in range(self.seq_len):
            sensors_padded[k] = X_norm[k][idx_k[:, 0], idx_k[:, 1]]  
            positions_padded[k] = pos_k

        target_norm = (target - self.mean[0, 0]) / self.std[0, 0]

        return (
            torch.from_numpy(np.ascontiguousarray(X_sparse)).float().permute(0, 3, 1, 2),
            torch.from_numpy(np.ascontiguousarray(sensors_padded)).float(),
            torch.from_numpy(np.ascontiguousarray(positions_padded)).float(),
            torch.from_numpy(np.ascontiguousarray(sensor_mask_padded)).float(),
            torch.from_numpy(np.ascontiguousarray(target_norm)).float().permute(2, 0, 1),
            torch.from_numpy(self.cylinder_mask),
        )
