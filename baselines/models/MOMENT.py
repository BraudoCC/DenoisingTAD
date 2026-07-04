"""
MOMENT: A Family of Open Time-series Foundation Models (ICML 2024).
Reconstruction-based anomaly detection via frozen T5 encoder + trainable head.

Checkpoint: /data/nishome/houchaochuan/large_model_checkpoints/moment
"""

import os
import shutil
import tempfile
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
import tqdm

# Add MOMENT repo to path
_MOMENT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'ltsm_repos', 'moment-main')
if _MOMENT_ROOT not in sys.path:
    sys.path.insert(0, _MOMENT_ROOT)

from momentfm import MOMENTPipeline
from momentfm.utils.utils import get_anomaly_criterion

from baselines.bridge import sequence_score_frame, reconstruction_array
from baselines.torch_utils import EarlyStoppingTorch, get_device

# Local checkpoint path
_MOMENT_CKPT = '/data/nishome/houchaochuan/large_model_checkpoints/moment'


class MOMENT:
    """MOMENT foundation model for reconstruction-based anomaly detection.

    Uses pretrained T5 encoder (frozen) + learnable linear reconstruction head.
    Anomaly score = MSE between input and reconstruction.
    """

    def __init__(
        self,
        seq_len: int = 512,
        input_dim: int = 1,
        epochs: int = 10,
        batch_size: int = 16,
        lr: float = 1e-4,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        patch_len: int = 8,
        mask_ratio: float = 0.0,     # 0 = observe all input, no random masking
        freeze_encoder: bool = True,
        freeze_embedder: bool = True,
        use_cuda: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.early_stopping_enabled = early_stopping
        self.epochs = epochs
        self.features = features
        self.lradj = lradj
        self.validation_size = validation_size

        self.__anomaly_score = None
        self.y_hats = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        if not os.path.isdir(_MOMENT_CKPT):
            raise FileNotFoundError(
                f"MOMENT checkpoint not found at {_MOMENT_CKPT}."
            )

        model_kwargs = {
            'task_name': 'reconstruction',
            'seq_len': seq_len,
            'patch_len': patch_len,
            'mask_ratio': mask_ratio,
            'freeze_encoder': freeze_encoder,
            'freeze_embedder': freeze_embedder,
            'freeze_head': False,
        }

        self.model = MOMENTPipeline.from_pretrained(
            _MOMENT_CKPT,
            model_kwargs=model_kwargs,
            local_files_only=True,
        )
        self.model.init()
        self.model = self.model.float().to(self.device)

        # Only head parameters are trainable (encoder/embedder frozen by default)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"  MOMENT: {trainable:,}/{total:,} trainable params")

        self.model_optim = optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad], lr=self.lr)
        self.criterion = nn.MSELoss()
        self.anomaly_criterion = get_anomaly_criterion('mse')

        self.checkpoint_dir = None
        self.early_stopping = (
            EarlyStoppingTorch(None, patience=self.patience)
            if self.early_stopping_enabled else None
        )

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='moment_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0

            loop = tqdm.tqdm(train_loader, total=len(train_loader), leave=True)
            for i, batch in enumerate(loop):
                # batch['feature']: [B, L, D] → MOMENT expects [B, D, L]
                x = batch['feature'].float().to(self.device).permute(0, 2, 1)

                self.model_optim.zero_grad()
                output = self.model(x_enc=x, mask=None)  # mask=None → random mask
                loss = self.criterion(output.reconstruction, x)
                loss.backward()
                self.model_optim.step()
                train_loss += loss.item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss / (i + 1))

            avg_loss = train_loss / max(len(train_loader), 1)
            print(f"Epoch {epoch}: train_loss={avg_loss:.6f}")

            if self.early_stopping_enabled and self.early_stopping is not None:
                self.early_stopping(avg_loss, self.model)
                if self.early_stopping.early_stop:
                    print(f"Early stopping at epoch {epoch}")
                    break

        if self.early_stopping_enabled and self.early_stopping is not None:
            ckpt_path = os.path.join(self.checkpoint_dir, 'best_network.pth')
            if os.path.exists(ckpt_path):
                self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))

    def decision_function(self, test_loader):
        self.model.eval()
        attens_energy = []
        y_hats = []

        loop = tqdm.tqdm(test_loader, total=len(test_loader), leave=True)
        with torch.no_grad():
            for i, batch in enumerate(loop):
                x = batch['feature'].float().to(self.device).permute(0, 2, 1)

                output = self.model(x_enc=x, mask=None)
                rec = output.reconstruction  # [B, D, L]

                # Per-point anomaly score: MSE per timestep
                B, D, L = x.shape
                score = torch.mean(self.anomaly_criterion(x, rec), dim=1)  # [B, L]

                attens_energy.append(score.detach().cpu().numpy())
                y_hats.append(rec.permute(0, 2, 1).detach().cpu().numpy())
                loop.set_description("Testing Phase")

        scores = np.concatenate(attens_energy, axis=0)  # [N, L]
        y_hats = np.concatenate(y_hats, axis=0)         # [N, L, D]

        self.__anomaly_score = scores
        self.y_hats = y_hats

        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)

        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        """Return (N, 4) array: [original, reconstructed, anomaly_score, label] per timestep."""
        self.model.eval()
        o_list, r_list, s_list = [], [], []

        with torch.no_grad():
            for batch in loader:
                x = batch['feature'].float().to(self.device).permute(0, 2, 1)

                output = self.model(x_enc=x, mask=None)
                rec = output.reconstruction

                B, D, L = x.shape
                score = torch.mean(self.anomaly_criterion(x, rec), dim=1)  # [B, L]

                o_list.append(x.permute(0, 2, 1).cpu().numpy())
                r_list.append(rec.permute(0, 2, 1).cpu().numpy())
                s_list.append(score.cpu().numpy())

        originals = np.concatenate(o_list, axis=0)
        recons = np.concatenate(r_list, axis=0)
        scores = np.concatenate(s_list, axis=0)
        return reconstruction_array(loader, originals, recons, scores)

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def get_y_hat(self) -> np.ndarray:
        return self.y_hats

    def param_statistic(self, save_file: str):
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        with open(save_file, "w") as f:
            f.write(f"MOMENT-large: {trainable:,} trainable / {total:,} total params\n")
