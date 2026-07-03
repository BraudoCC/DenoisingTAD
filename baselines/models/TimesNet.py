"""
TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis (ICLR 2023).
Reconstruction-based anomaly detection via FFT → 2D Conv → aggregation.
"""

import math
import os
import shutil
import tempfile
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


# ── Embedding ─────────────────────────────────────────────────────────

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


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        padding = 1
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=padding,
                                    padding_mode='circular', bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x: torch.Tensor):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, x_mark=None):
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


# ── TimesNet Core ─────────────────────────────────────────────────────

class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6):
        super().__init__()
        kernels = [nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
                   for i in range(num_kernels)]
        self.kernels = nn.ModuleList(kernels)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return torch.stack([k(x) for k in self.kernels], dim=-1).mean(-1)


def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, seq_len: int = 96, top_k: int = 3, d_model: int = 8,
                 d_ff: int = 16, num_kernels: int = 6):
        super().__init__()
        self.seq_len = seq_len
        self.k = top_k
        self.conv = nn.Sequential(
            Inception_Block_V1(d_model, d_ff, num_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model, num_kernels),
        )

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)
        res = []
        for i in range(self.k):
            period = int(period_list[i])
            if period < 2:
                continue
            length = ((self.seq_len // period) + 1) * period if self.seq_len % period != 0 else self.seq_len
            padding = torch.zeros(B, length - self.seq_len, N, device=x.device)
            out = torch.cat([x, padding], dim=1)
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)[:, :T, :]
            res.append(out)
        if not res:
            return x
        res = torch.stack(res, dim=-1)
        period_weight = F.softmax(period_weight[:, :len(res)], dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        return torch.sum(res * period_weight, -1) + x


class TimesNetModel(nn.Module):
    def __init__(self, seq_len: int = 96, input_dim: int = 1, d_model: int = 8,
                 e_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.enc_embedding = DataEmbedding(input_dim, d_model, dropout)
        self.blocks = nn.ModuleList([TimesBlock(seq_len=seq_len) for _ in range(e_layers)])
        self.layer_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, input_dim, bias=True)

    def anomaly_detection(self, x_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        enc_out = self.enc_embedding(x_enc, None)
        for block in self.blocks:
            enc_out = self.layer_norm(block(enc_out))
        dec_out = self.projection(enc_out)

        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.anomaly_detection(x_enc)


class TimesNet:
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
        d_model: int = 8,
        d_ff: int = 16,
        dropout: float = 0.1,
        e_layers: int = 1,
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

        self.model = TimesNetModel(
            seq_len=self.seq_len, input_dim=self.input_dim,
            d_model=d_model, e_layers=e_layers, dropout=dropout,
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
        self.checkpoint_dir = tempfile.mkdtemp(prefix='timesnet_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            loop = tqdm.tqdm(iter_reconstruct_batches(train_loader), total=len(train_loader), leave=True)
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
                self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))

    def decision_function(self, test_loader):
        self.model.eval()
        attens_energy = []
        y_hats = []
        loop = tqdm.tqdm(iter_reconstruct_batches(test_loader), total=len(test_loader), leave=True)
        with torch.no_grad():
            for i, (batch_x, _) in enumerate(loop):
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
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
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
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
        model_stats = torchinfo.summary(self.model, input_size=self.input_shape, verbose=0)
        with open(save_file, "w") as f:
            f.write(str(model_stats))
