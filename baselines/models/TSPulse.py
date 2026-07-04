"""
TSPulse: Masked Autoencoder for Time Series (IBM Granite, 2025).
Reconstruction-based anomaly detection. ~1M params, zero-shot via pretrained checkpoint.

Checkpoint: /data/nishome/houchaochuan/large_model_checkpoints/tspulse
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import tqdm

# Add granite-tsfm repo to path (parent of tsfm_public)
_TSPULSE_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'ltsm_repos', 'granite-tsfm')
if _TSPULSE_ROOT not in sys.path:
    sys.path.insert(0, _TSPULSE_ROOT)

from tsfm_public.models.tspulse import TSPulseForReconstruction

from baselines.bridge import sequence_score_frame, reconstruction_array
from baselines.torch_utils import get_device

_TSPULSE_CKPT = '/data/nishome/houchaochuan/large_model_checkpoints/tspulse'


class TSPulse:
    """TSPulse masked autoencoder — zero-shot reconstruction-based anomaly detection.

    Uses both time-domain and FFT reconstruction for anomaly scoring.
    """

    def __init__(
        self,
        seq_len: int = 512,
        pred_len: int = 1,
        input_dim: int = 1,
        epochs: int = 1,
        batch_size: int = 64,
        lr: float = 1e-4,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        score_mode: str = "combined",  # "time", "fft", or "combined"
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
        self.score_mode = score_mode

        self.__anomaly_score = None
        self.y_hats = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        if not os.path.isdir(_TSPULSE_CKPT):
            raise FileNotFoundError(
                f"TSPulse checkpoint not found at {_TSPULSE_CKPT}")

        self.model = TSPulseForReconstruction.from_pretrained(_TSPULSE_CKPT)
        self.model = self.model.float().to(self.device)
        self.model.eval()

        total = sum(p.numel() for p in self.model.parameters())
        print(f"  TSPulse: {total:,} params (zero-shot)")

        self.checkpoint_dir = None
        self.early_stopping = None

    def fit(self, train_loader):
        """No-op: TSPulse used zero-shot."""
        print("  TSPulse: zero-shot, skipping training")

    def decision_function(self, test_loader):
        self.model.eval()
        attens_energy = []
        y_hats = []

        loop = tqdm.tqdm(test_loader, total=len(test_loader), leave=True)
        with torch.no_grad():
            for batch in loop:
                x = batch['feature'].float().to(self.device)  # [B, L, D]

                output = self.model(past_values=x, return_loss=False)

                # Time-domain reconstruction
                time_rec = output.reconstruction_outputs  # [B, L, D]
                time_err = torch.mean((time_rec - x) ** 2, dim=-1)  # [B, L]

                # FFT reconstruction (if available)
                fft_rec = getattr(output, 'reconstructed_ts_from_fft', None)
                if fft_rec is not None:
                    fft_err = torch.mean((fft_rec - x) ** 2, dim=-1)  # [B, L]
                else:
                    fft_err = time_err

                if self.score_mode == "time":
                    score = time_err
                elif self.score_mode == "fft":
                    score = fft_err
                else:  # combined
                    score = (time_err + fft_err) / 2.0

                attens_energy.append(score.detach().cpu().numpy())
                y_hats.append(time_rec.detach().cpu().numpy())
                loop.set_description("Testing Phase")

        scores = np.concatenate(attens_energy, axis=0)
        self.__anomaly_score = scores
        self.y_hats = np.concatenate(y_hats, axis=0)
        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        self.model.eval()
        o_list, r_list, s_list = [], [], []

        with torch.no_grad():
            for batch in loader:
                x = batch['feature'].float().to(self.device)
                output = self.model(past_values=x, return_loss=False)

                time_rec = output.reconstruction_outputs
                time_err = torch.mean((time_rec - x) ** 2, dim=-1)

                fft_rec = getattr(output, 'reconstructed_ts_from_fft', None)
                if fft_rec is not None:
                    fft_err = torch.mean((fft_rec - x) ** 2, dim=-1)
                else:
                    fft_err = time_err

                if self.score_mode == "time":
                    score = time_err
                elif self.score_mode == "fft":
                    score = fft_err
                else:
                    score = (time_err + fft_err) / 2.0

                o_list.append(x.cpu().numpy())
                r_list.append(time_rec.cpu().numpy())
                s_list.append(score.cpu().numpy())

        return reconstruction_array(loader,
            np.concatenate(o_list, axis=0),
            np.concatenate(r_list, axis=0),
            np.concatenate(s_list, axis=0))

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def param_statistic(self, save_file: str):
        total = sum(p.numel() for p in self.model.parameters())
        with open(save_file, "w") as f:
            f.write(f"TSPulse: {total:,} params (zero-shot)\n")
