"""
FreMLP: Frequency-domain MLP for time series anomaly detection.

Point-wise reconstruction model — no patching.
Architecture: PointEmbedding -> FreMLPBlock stack -> Reconstruction head.
FreMLPBlock: FFT -> ComplexMLP(feature mixing) -> Softshrink(denoising) -> iFFT.
"""

import math
import os
import shutil
import tempfile
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.fft
import torch.nn.functional as F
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


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float().requires_grad_(False)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1)]


class PointEmbedding(nn.Module):
    """Point-wise value embedding + positional encoding (no patching)."""

    def __init__(self, input_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.value_embedding = nn.Linear(input_dim, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: [B, L, D]
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class FreMLPBlock(nn.Module):
    """
    Frequency-domain MLP Block.
    FFT -> ComplexMLP(feature mixing) -> Softshrink(denoising) -> iFFT.
    """

    def __init__(
        self,
        d_model: int = 512,
        sparsity_threshold: float = 0.01,
        scale: float = 0.02,
    ):
        super().__init__()
        self.d_model = d_model
        self.sparsity_threshold = sparsity_threshold

        self.weight_real = nn.Parameter(scale * torch.randn(d_model, d_model))
        self.weight_imag = nn.Parameter(scale * torch.randn(d_model, d_model))
        self.bias_real = nn.Parameter(scale * torch.randn(d_model))
        self.bias_imag = nn.Parameter(scale * torch.randn(d_model))

    def complex_mlp(self, x_freq):
        """Complex-valued MLP: (a+ib)(w_r+iw_i) = (a*w_r - b*w_i) + i(a*w_i + b*w_r)."""
        out_real = F.relu(
            torch.einsum('...d,dd->...d', x_freq.real, self.weight_real) -
            torch.einsum('...d,dd->...d', x_freq.imag, self.weight_imag) +
            self.bias_real
        )
        out_imag = F.relu(
            torch.einsum('...d,dd->...d', x_freq.imag, self.weight_real) +
            torch.einsum('...d,dd->...d', x_freq.real, self.weight_imag) +
            self.bias_imag
        )
        out = torch.stack([out_real, out_imag], dim=-1)
        out = F.softshrink(out, lambd=self.sparsity_threshold)
        return torch.view_as_complex(out)

    def forward(self, x: torch.Tensor):
        # x: [B, L, D]
        seq_len = x.shape[1]
        x_freq = torch.fft.rfft(x, dim=1, norm='ortho')
        x_freq = self.complex_mlp(x_freq)
        out = torch.fft.irfft(x_freq, n=seq_len, dim=1, norm='ortho')
        return out


class FreMLPEncoder(nn.Module):
    """Stack of FreMLPBlock layers with optional LayerNorm."""

    def __init__(
        self,
        d_model: int,
        e_layers: int,
        sparsity_threshold: float = 0.01,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            FreMLPBlock(d_model=d_model, sparsity_threshold=sparsity_threshold)
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model) if use_layer_norm else None

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class FreMLPModel(nn.Module):
    """
    FreMLP reconstruction model for anomaly detection.
    Point-wise encoding → Frequency-domain MLP → Linear reconstruction head.
    """

    def __init__(self, configs, sparsity_threshold: float = 0.01):
        super().__init__()
        self.seq_len = configs.seq_len
        self.input_dim = configs.input_c

        self.point_embedding = PointEmbedding(
            configs.input_c, configs.d_model, configs.dropout
        )

        self.encoder = FreMLPEncoder(
            d_model=configs.d_model,
            e_layers=configs.e_layers,
            sparsity_threshold=sparsity_threshold,
            use_layer_norm=True,
        )

        self.recon_head = nn.Linear(configs.d_model, configs.input_c)

    def anomaly_detection(self, x_enc: torch.Tensor) -> torch.Tensor:
        # x_enc: [B, L, D]
        means = x_enc.mean(dim=1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        # [B, L, D] -> [B, L, d_model]
        enc_out = self.point_embedding(x_enc)
        enc_out = self.encoder(enc_out)
        # [B, L, d_model] -> [B, L, D]
        dec_out = self.recon_head(enc_out)

        dec_out = dec_out * stdev + means
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.anomaly_detection(x_enc)


class FreMLP:
    """FreMLP trainer / inference wrapper compatible with baselines.runner."""

    def __init__(
        self,
        seq_len: int = 96,
        input_dim: int = 1,
        epochs: int = 10,
        batch_size: int = 128,
        lr: float = 1e-4,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        d_model: int = 128,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        factor: int = 5,
        activation: str = "gelu",
        e_layers: int = 3,
        sparsity_threshold: float = 0.01,
        use_cuda: bool = True,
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

        configs = SimpleNamespace(
            seq_len=self.seq_len,
            pred_len=self.seq_len,
            input_c=self.input_dim,
            c_out=self.input_dim,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            factor=factor,
            activation=activation,
            e_layers=e_layers,
        )

        self.model = FreMLPModel(
            configs=configs, sparsity_threshold=sparsity_threshold
        ).float().to(self.device)
        self.model_optim = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        self.anomaly_criterion = nn.MSELoss(reduction="none")

        self.checkpoint_dir = None
        self.early_stopping = (
            EarlyStoppingTorch(None, patience=self.patience)
            if self.early_stopping_enabled else None
        )
        self.input_shape = (self.batch_size, self.seq_len, self.input_dim)

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='fremlp_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0

            loop = tqdm.tqdm(
                iter_reconstruct_batches(train_loader),
                total=len(train_loader), leave=True
            )
            for i, (batch_x, _) in enumerate(loop):
                self.model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_x)
                loss.backward()
                self.model_optim.step()

                train_loss += loss.item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss / (i + 1))

            avg_loss = train_loss / max(len(train_loader), 1)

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
                self.model.load_state_dict(
                    torch.load(ckpt_path, map_location=self.device)
                )
                print(f"Loaded best checkpoint from {ckpt_path}")

    def decision_function(self, test_loader):
        self.model.eval()
        attens_energy = []
        y_hats = []

        loop = tqdm.tqdm(
            iter_reconstruct_batches(test_loader),
            total=len(test_loader), leave=True
        )
        with torch.no_grad():
            for i, (batch_x, _) in enumerate(loop):
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)

                window_score = score.detach().cpu().numpy()
                window_pred = outputs.detach().cpu().numpy()
                attens_energy.append(window_score)
                y_hats.append(window_pred)
                loop.set_description("Testing Phase")

        scores = np.concatenate(attens_energy, axis=0)
        y_hats = np.concatenate(y_hats, axis=0)
        self.__anomaly_score = scores
        self.y_hats = y_hats

        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)

        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        """Return (N, 4) array: [original, reconstructed, anomaly_score, label] per timestep."""
        self.model.eval()
        originals_list, recons_list, scores_list = [], [], []

        with torch.no_grad():
            for batch_x, _ in iter_reconstruct_batches(loader):
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
                originals_list.append(batch_x.cpu().numpy())
                recons_list.append(outputs.cpu().numpy())
                scores_list.append(score.cpu().numpy())

        originals = np.concatenate(originals_list, axis=0)
        recons = np.concatenate(recons_list, axis=0)
        scores = np.concatenate(scores_list, axis=0)
        return reconstruction_array(loader, originals, recons, scores)

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def get_y_hat(self) -> np.ndarray:
        return self.y_hats

    def param_statistic(self, save_file: str):
        if torchinfo is None:
            raise ImportError("torchinfo is required for param_statistic.")
        model_stats = torchinfo.summary(
            self.model, input_size=self.input_shape, verbose=0
        )
        with open(save_file, "w") as f:
            f.write(str(model_stats))
