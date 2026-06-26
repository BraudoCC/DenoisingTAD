"""Sliding-window TSDataset from preprocessed .npy files + DataLoader factory."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class TSDataset(Dataset):
    """
    Sliding-window dataset from preprocessed .npy arrays.
    Batch format: {'feature': (B, seq_len, C), 'label': (B, seq_len), 'id': (B, seq_len),
                   'predict_target': (B, pred_len, C), 'predict_label': (B, pred_len),
                   'predict_indices': (B, pred_len)}
    """

    def __init__(self, data, labels, seq_len, stride=1, pred_len=0, device='cpu'):
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[:, None]
        self.data = torch.from_numpy(data).float().to(device)
        self.labels = torch.from_numpy(np.asarray(labels)).long().to(device)
        self.indices = torch.arange(len(data)).long().to(device)
        self.seq_len = seq_len
        self.stride = stride
        self.pred_len = int(pred_len)
        self.num_windows = max(0, (len(self.data) - seq_len - self.pred_len) // stride + 1)

    def __len__(self):
        return self.num_windows

    def __getitem__(self, idx):
        s = idx * self.stride
        e = s + self.seq_len
        p_end = e + self.pred_len

        return {
            'feature': self.data[s:e],
            'label': self.labels[s:e],
            'id': self.indices[s:e],
            'predict_target': self.data[e:p_end],
            'predict_label': self.labels[e:p_end],
            'predict_indices': self.indices[e:p_end],
        }


def create_dataloaders(processed_dir, dataset_name, seq_len=96, stride=1, pred_len=0,
                       batch_size=128, test_batch_size=256, num_workers=0, device='cpu'):
    """Create train/test DataLoaders from preprocessed .npy data."""
    import os

    ds_dir = os.path.join(processed_dir, dataset_name)
    train_data = np.load(os.path.join(ds_dir, 'train.npy'))
    train_labels = np.zeros(len(train_data), dtype=np.int32)
    test_data = np.load(os.path.join(ds_dir, 'test.npy'))
    test_labels = np.load(os.path.join(ds_dir, 'test_labels.npy'))

    train_ds = TSDataset(train_data, train_labels, seq_len, stride, pred_len, device)
    test_ds = TSDataset(test_data, test_labels, seq_len, stride, pred_len, device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=test_batch_size, shuffle=False, drop_last=False, num_workers=num_workers)

    return train_ds, train_loader, test_ds, test_loader
