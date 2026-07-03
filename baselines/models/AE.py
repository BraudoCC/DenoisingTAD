"""
AE: Simple MLP AutoEncoder for time series anomaly detection.
Flattens the input window → compresses through bottleneck → reconstructs.
Anomaly score = per-point MSE between input and reconstruction.
"""

import os
import shutil
import tempfile

import numpy as np
import torch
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
    get_device,
)


class AEModel(nn.Module):
    """MLP Autoencoder with symmetric encoder/decoder stacks."""

    def __init__(self, n_input: int, hidden_neurons=(64, 32), dropout_rate: float = 0.2,
                 batch_norm: bool = True, hidden_activation: str = 'relu'):
        super().__init__()
        self.n_input = n_input
        self.activation = F.relu if hidden_activation == 'relu' else F.gelu

        layers_enc = [n_input] + list(hidden_neurons)
        layers_dec = list(reversed(layers_enc))

        self.encoder = nn.Sequential()
        for idx in range(len(layers_enc) - 1):
            self.encoder.add_module(f"linear{idx}", nn.Linear(layers_enc[idx], layers_enc[idx + 1]))
            if batch_norm:
                self.encoder.add_module(f"bn{idx}", nn.BatchNorm1d(layers_enc[idx + 1]))
            self.encoder.add_module(f"act{idx}", nn.ReLU() if hidden_activation == 'relu' else nn.GELU())
            self.encoder.add_module(f"drop{idx}", nn.Dropout(dropout_rate))

        self.decoder = nn.Sequential()
        for idx in range(len(layers_dec) - 1):
            self.decoder.add_module(f"linear{idx}", nn.Linear(layers_dec[idx], layers_dec[idx + 1]))
            if batch_norm and idx < len(layers_dec) - 2:
                self.decoder.add_module(f"bn{idx}", nn.BatchNorm1d(layers_dec[idx + 1]))
            self.decoder.add_module(f"act{idx}", nn.ReLU() if hidden_activation == 'relu' else nn.GELU())
            if idx < len(layers_dec) - 2:
                self.decoder.add_module(f"drop{idx}", nn.Dropout(dropout_rate))

    def forward(self, x):
        # x: [B, L, D] → flatten → encode → decode → reshape
        B, L, D = x.shape
        x_flat = x.reshape(B, L * D)
        z = self.encoder(x_flat)
        out = self.decoder(z)
        return out.reshape(B, L, D)


class AE:
    """Simple MLP AutoEncoder for reconstruction-based anomaly detection."""

    def __init__(
        self,
        seq_len: int = 100,
        input_dim: int = 1,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        patience: int = 3,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        d_model: int = 64,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        factor: int = 5,
        activation: str = "gelu",
        e_layers: int = 3,
        hidden_neurons: str = "64,32",
        batch_norm: bool = True,
        weight_decay: float = 1e-5,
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

        hn = [int(x) for x in hidden_neurons.split(',')]
        n_input = self.seq_len * self.input_dim
        self.model = AEModel(
            n_input=n_input, hidden_neurons=tuple(hn),
            dropout_rate=dropout, batch_norm=batch_norm,
        ).float().to(self.device)

        self.model_optim = optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=weight_decay)
        self.criterion = nn.MSELoss()
        self.anomaly_criterion = nn.MSELoss(reduction="none")

        self.checkpoint_dir = None
        self.early_stopping = (
            EarlyStoppingTorch(None, patience=self.patience)
            if self.early_stopping_enabled else None
        )

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='ae_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            loop = tqdm.tqdm(iter_reconstruct_batches(train_loader),
                             total=len(train_loader), leave=True)
            for i, (batch_x, _) in enumerate(loop):
                batch_x = batch_x.float().to(self.device)

                # MinMax normalize per window (as in original AE)
                x_min = batch_x.min(dim=1, keepdim=True)[0]
                x_max = batch_x.max(dim=1, keepdim=True)[0]
                x_norm = (batch_x - x_min) / (x_max - x_min + 1e-8)

                self.model_optim.zero_grad()
                outputs = self.model(x_norm)
                loss = self.criterion(outputs, x_norm)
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
                x_min = batch_x.min(dim=1, keepdim=True)[0]
                x_max = batch_x.max(dim=1, keepdim=True)[0]
                x_norm = (batch_x - x_min) / (x_max - x_min + 1e-8)
                outputs = self.model(x_norm)
                # Score on original scale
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
                x_min = batch_x_gpu.min(dim=1, keepdim=True)[0]
                x_max = batch_x_gpu.max(dim=1, keepdim=True)[0]
                x_norm = (batch_x_gpu - x_min) / (x_max - x_min + 1e-8)
                outputs = self.model(x_norm)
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
        in_shape = (self.batch_size, self.seq_len, self.input_dim)
        model_stats = torchinfo.summary(self.model, input_size=in_shape, verbose=0)
        with open(save_file, "w") as f:
            f.write(str(model_stats))
