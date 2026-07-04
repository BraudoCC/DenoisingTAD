"""
Chronos-Bolt: Pretrained Time Series Foundation Model (Amazon, 2024).
Zero-shot forecast-based anomaly detection — no training, no fine-tuning.

Anomaly score = |actual - median_forecast| for each timestep (1-step ahead).

Checkpoint: /data/nishome/houchaochuan/large_model_checkpoints/chronos
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import tqdm

# Add Chronos repo to path
_CHRONOS_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'ltsm_repos', 'chronos-forecasting-main', 'src')
if _CHRONOS_ROOT not in sys.path:
    sys.path.insert(0, _CHRONOS_ROOT)

from chronos import BaseChronosPipeline

from baselines.bridge import sequence_score_frame, reconstruction_array
from baselines.torch_utils import get_device

_CHRONOS_CKPT = '/data/nishome/houchaochuan/large_model_checkpoints/chronos'


class Chronos:
    """Chronos-Bolt small (48M params) — zero-shot forecast-based anomaly detection.

    Uses 1-step-ahead forecast error as per-point anomaly score.
    No training needed (fit is a no-op).
    """

    def __init__(
        self,
        seq_len: int = 512,
        pred_len: int = 1,
        input_dim: int = 1,
        epochs: int = 1,
        batch_size: int = 32,
        lr: float = 1e-4,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        use_cuda: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.features = features
        self.validation_size = validation_size

        self.__anomaly_score = None
        self.y_hats = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        if not os.path.isdir(_CHRONOS_CKPT):
            raise FileNotFoundError(
                f"Chronos checkpoint not found at {_CHRONOS_CKPT}")

        self.pipeline = BaseChronosPipeline.from_pretrained(
            _CHRONOS_CKPT,
            torch_dtype=torch.float32,
        )
        self.pipeline.model.to(self.device)

        self.checkpoint_dir = None
        self.early_stopping = None  # no training, no early stopping

    def fit(self, train_loader):
        """No-op: Chronos is pretrained and used zero-shot."""
        print("  Chronos: zero-shot, skipping training")

    def decision_function(self, test_loader):
        """Compute per-point anomaly scores via 1-step-ahead forecast."""
        # Extract full time series data from test loader
        all_data = []
        all_labels = []
        for batch in test_loader:
            all_data.append(batch['feature'])
            all_labels.append(batch['label'])
        data = torch.cat(all_data, dim=0)  # [N_windows, seq_len, D]
        labels = torch.cat(all_labels, dim=0)  # [N_windows, seq_len]

        N, L, D = data.shape
        # Full time series length
        ts_len = N + L - 1  # stride=1

        # Recover the full time series from sliding windows
        ts_data = np.zeros(ts_len)
        ts_count = np.zeros(ts_len)
        for i in range(N):
            ts_data[i:i + L] += data[i, :, 0].cpu().numpy()
            ts_count[i:i + L] += 1
        ts_count[ts_count == 0] = 1
        ts_data /= ts_count

        # Labels: use the dataset's native per-timestep labels (not windowed)
        labels_1d = test_loader.dataset.labels.cpu().numpy()
        assert len(labels_1d) == ts_len, f"Label mismatch: {len(labels_1d)} vs {ts_len}"

        # Create forecast windows: for each t in [L-1, ts_len-1], forecast the next point
        context_len = min(self.seq_len, 2048)  # Chronos max context
        scores = np.zeros(ts_len)
        scores[:L - 1] = 0  # first L-1 points have no forecast

        print(f"  Forecasting {ts_len - L + 1} points...")
        windows = []
        for t in range(L - 1, ts_len):
            s = max(0, t - context_len + 1)
            win = ts_data[s:t + 1]
            windows.append(win)

        # Batch forecast
        for i in tqdm.tqdm(range(0, len(windows), self.batch_size * 2)):
            batch_wins = windows[i:i + self.batch_size * 2]
            # Pad to equal length (left-pad with NaN)
            max_len = max(len(w) for w in batch_wins)
            padded = np.full((len(batch_wins), max_len), np.nan, dtype=np.float32)
            for j, w in enumerate(batch_wins):
                padded[j, -len(w):] = w

            context = torch.from_numpy(padded)
            quantiles, median = self.pipeline.predict_quantiles(
                context, prediction_length=1)

            # Anomaly score = |actual - median|
            for j, w in enumerate(batch_wins):
                t_idx = L - 1 + i + j
                if t_idx < ts_len:
                    actual = ts_data[t_idx]
                    pred = median[j, 0].item()
                    if np.isnan(pred):
                        scores[t_idx] = 0.0
                    else:
                        scores[t_idx] = abs(actual - pred)

        # Create score dataframe for VUS-PR
        import pandas as pd
        score_df = pd.DataFrame({
            'id': np.arange(ts_len),
            'y_true': labels_1d,
            'score': scores,
        })

        self.__anomaly_score = scores
        return score_df

    def get_reconstruction_array(self, loader):
        """Return (N, 4) forecast-based approximation."""
        all_data, all_labels = [], []
        for batch in loader:
            all_data.append(batch['feature'])
            all_labels.append(batch['label'])
        data = torch.cat(all_data, dim=0)
        labels = torch.cat(all_labels, dim=0)
        N, L, D = data.shape
        ts_len = N + L - 1

        ts_data = np.zeros(ts_len)
        ts_count = np.zeros(ts_len)
        for i in range(N):
            ts_data[i:i + L] += data[i, :, 0].cpu().numpy()
            ts_count[i:i + L] += 1
        ts_count[ts_count == 0] = 1
        ts_data /= ts_count

        labels_1d = loader.dataset.labels.cpu().numpy()
        scores = self.__anomaly_score
        if scores is None or len(scores) != ts_len:
            scores = np.zeros(ts_len)

        arr = np.column_stack([
            ts_data,         # original
            ts_data,         # no reconstruction (placeholder)
            scores,          # anomaly score
            labels_1d,       # label
        ])
        return arr

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def param_statistic(self, save_file: str):
        total = sum(p.numel() for p in self.pipeline.model.parameters())
        with open(save_file, "w") as f:
            f.write(f"Chronos-Bolt-small: {total:,} params (zero-shot, no training)\n")
