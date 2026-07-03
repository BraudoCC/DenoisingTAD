"""
FITS: Frequency Interpolation Time Series (KDD 2024).
RFFT → low-pass filter → complex linear upsampling → iRFFT reconstruction.
Downsampled input, full-window reconstruction via frequency-domain interpolation.
"""

import os
import shutil
import tempfile

import numpy as np
import torch
import torch.fft
from torch import nn, optim

try:
    import torchinfo
except ImportError:
    torchinfo = None
import tqdm

from baselines.bridge import iter_reconstruct_batches, sequence_score_frame, reconstruction_array
from baselines.torch_utils import (
    EarlyStoppingTorch,
    adjust_learning_rate,
    get_device,
)


class FITSModel(nn.Module):
    """FITS core: downsample → RFFT → keep low-freq → complex linear upsampling → iRFFT."""

    def __init__(self, seq_len: int, pred_len: int, input_dim: int, cut_freq: int,
                 individual: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.individual = individual
        self.channels = input_dim
        self.dominance_freq = cut_freq
        self.length_ratio = (seq_len + pred_len) / seq_len

        if individual:
            self.freq_upsampler = nn.ModuleList([
                nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio))
                .to(torch.cfloat) for _ in range(self.channels)
            ])
        else:
            self.freq_upsampler = nn.Linear(
                self.dominance_freq, int(self.dominance_freq * self.length_ratio)
            ).to(torch.cfloat)

    def forward(self, x):
        B, _, D = x.shape
        # RIN normalization
        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)

        # RFFT → low-pass filter → keep only dominance_freq bins
        low_specx = torch.fft.rfft(x, dim=1)
        low_specx[:, self.dominance_freq:] = 0
        low_specx = low_specx[:, :self.dominance_freq, :]

        # Complex linear upsampling
        up_target = int(self.dominance_freq * self.length_ratio)
        max_bins = (self.seq_len + self.pred_len) // 2 + 1
        up_target = min(up_target, max_bins)

        if self.individual:
            up_parts = []
            for i in range(self.channels):
                out_i = self.freq_upsampler[i](low_specx[:, :, i])
                up_parts.append(out_i[:, :up_target])
            low_specxy_ = torch.stack(up_parts, dim=-1)
        else:
            low_specxy_ = self.freq_upsampler(
                low_specx.permute(0, 2, 1)).permute(0, 2, 1)[:, :up_target, :]

        # Zero-pad to full frequency length and iRFFT
        full_len = (self.seq_len + self.pred_len) // 2 + 1
        low_specxy = torch.zeros(B, full_len, D, dtype=low_specxy_.dtype, device=low_specxy_.device)
        low_specxy[:, :up_target, :] = low_specxy_
        low_xy = torch.fft.irfft(low_specxy, dim=1)
        low_xy = low_xy * self.length_ratio

        # Reverse RIN
        xy = low_xy * torch.sqrt(x_var) + x_mean
        return xy

    def anomaly_detection(self, x_enc):
        return self.forward(x_enc)

    def forward_full(self, x_enc):
        return self.anomaly_detection(x_enc)


class FITS:
    """FITS trainer / inference wrapper for anomaly detection."""

    def __init__(
        self,
        seq_len: int = 96,
        input_dim: int = 1,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 1e-3,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        d_model: int = 64,       # not used, kept for compat
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        factor: int = 5,
        activation: str = "gelu",
        e_layers: int = 3,
        patch_len: int = 16,
        stride: int = 8,
        cut_freq: int = 12,
        dsr: int = 4,
        individual: bool = True,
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
        self.dsr = dsr

        self.__anomaly_score = None
        self.y_hats = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        # Downsampled input length and prediction length
        input_len = self.seq_len // self.dsr
        pred_len = self.seq_len - input_len

        # Clamp cut_freq to available frequency bins (rfft gives input_len//2 + 1 bins)
        max_freq = input_len // 2 + 1
        cut_freq = min(cut_freq, max_freq)

        self.model = FITSModel(
            seq_len=input_len, pred_len=pred_len, input_dim=self.input_dim,
            cut_freq=cut_freq, individual=individual,
        ).float().to(self.device)

        self.model_optim = optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.model_optim, step_size=5, gamma=0.75)
        self.criterion = nn.MSELoss()
        self.anomaly_criterion = nn.MSELoss(reduction="none")

        self.checkpoint_dir = None
        self.early_stopping = (
            EarlyStoppingTorch(None, patience=self.patience)
            if self.early_stopping_enabled else None
        )

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='fits_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            loop = tqdm.tqdm(iter_reconstruct_batches(train_loader),
                             total=len(train_loader), leave=True)
            for i, (batch_x, _) in enumerate(loop):
                batch_x = batch_x.float().to(self.device)
                # Downsample input
                x_down = batch_x[:, ::self.dsr, :]
                self.model_optim.zero_grad()
                output = self.model(x_down)
                loss = self.criterion(output, batch_x)
                loss.backward()
                self.model_optim.step()
                train_loss += loss.item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss / (i + 1))

            avg_loss = train_loss / max(len(train_loader), 1)
            self.scheduler.step()

            if self.early_stopping_enabled and self.early_stopping is not None:
                self.early_stopping(avg_loss, self.model)
                if self.early_stopping.early_stop:
                    print(f"Early stopping at epoch {epoch}")
                    break

            print(f"Epoch {epoch}: train_loss={avg_loss:.6f}")
            adjust_learning_rate(self.model_optim, epoch + 1, self.lradj, self.lr)

        if self.early_stopping_enabled and self.early_stopping is not None:
            ckpt_path = os.path.join(self.checkpoint_dir, 'best_network.pth')
            if os.path.exists(ckpt_path):
                self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))

    def decision_function(self, test_loader):
        self.model.eval()
        attens_energy = []
        y_hats = []
        loop = tqdm.tqdm(iter_reconstruct_batches(test_loader),
                         total=len(test_loader), leave=True)
        with torch.no_grad():
            for i, (batch_x, _) in enumerate(loop):
                batch_x = batch_x.float().to(self.device)
                x_down = batch_x[:, ::self.dsr, :]
                outputs = self.model(x_down)
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
                attens_energy.append(score.detach().cpu().numpy())
                y_hats.append(outputs.detach().cpu().numpy())
                loop.set_description("Testing Phase")

        scores = np.concatenate(attens_energy, axis=0)
        self.__anomaly_score = scores
        self.y_hats = np.concatenate(y_hats, axis=0)
        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)
        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        self.model.eval()
        o_list, r_list, s_list = [], [], []
        with torch.no_grad():
            for batch_x, _ in iter_reconstruct_batches(loader):
                batch_x_gpu = batch_x.float().to(self.device)
                x_down = batch_x_gpu[:, ::self.dsr, :]
                outputs = self.model(x_down)
                score = torch.mean(self.anomaly_criterion(batch_x_gpu, outputs), dim=-1)
                o_list.append(batch_x.cpu().numpy())
                r_list.append(outputs.cpu().numpy())
                s_list.append(score.cpu().numpy())
        return reconstruction_array(loader,
            np.concatenate(o_list, axis=0),
            np.concatenate(r_list, axis=0),
            np.concatenate(s_list, axis=0))

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def get_y_hat(self) -> np.ndarray:
        return self.y_hats

    def param_statistic(self, save_file: str):
        if torchinfo is None:
            raise ImportError("torchinfo required for param_statistic.")
        in_shape = (self.batch_size, self.seq_len // self.dsr, self.input_dim)
        model_stats = torchinfo.summary(self.model, input_size=in_shape, verbose=0)
        with open(save_file, "w") as f:
            f.write(str(model_stats))
