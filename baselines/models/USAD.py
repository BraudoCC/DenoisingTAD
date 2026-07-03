"""
USAD: UnSupervised Anomaly Detection on multivariate time series (KDD 2020).
Two autoencoders with adversarial training. Anomaly score = weighted dual reconstruction error.
"""

import os
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
import tqdm

from baselines.bridge import iter_reconstruct_batches, sequence_score_frame, reconstruction_array
from baselines.torch_utils import EarlyStoppingTorch, get_device


class USADModel(nn.Module):
    def __init__(self, n_feats: int, n_window: int = 5):
        super().__init__()
        self.n_feats = n_feats
        self.n_window = n_window
        self.n = n_feats * n_window
        self.n_hidden = 16
        self.n_latent = 5

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.n, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n_latent), nn.ReLU(True),
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(self.n_latent, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(self.n_latent, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n_hidden), nn.ReLU(True),
            nn.Linear(self.n_hidden, self.n), nn.Sigmoid(),
        )

    def forward(self, x):
        bs = x.shape[0]
        z = self.encoder(x.view(bs, self.n))
        ae1 = self.decoder1(z)
        ae2 = self.decoder2(z)
        ae2ae1 = self.decoder2(self.encoder(ae1))
        return ae1.view(bs, self.n), ae2.view(bs, self.n), ae2ae1.view(bs, self.n)


class USAD:
    def __init__(
        self,
        seq_len: int = 5,
        input_dim: int = 1,
        epochs: int = 10,
        batch_size: int = 128,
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
        self.input_dim = input_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.early_stopping_enabled = early_stopping
        self.features = features
        self.lradj = lradj
        self.validation_size = validation_size

        self.__anomaly_score = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        self.model = USADModel(n_feats=self.input_dim, n_window=self.seq_len).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, 5, 0.9)
        self.criterion = nn.MSELoss(reduction='none')

        self.checkpoint_dir = None
        self.early_stopping = (
            EarlyStoppingTorch(None, patience=self.patience)
            if self.early_stopping_enabled else None
        )

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='usad_ckpt_')
        if self.early_stopping_enabled and self.early_stopping is not None:
            self.early_stopping.save_path = self.checkpoint_dir

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            n_weight = epoch + 1
            avg_loss = 0
            loop = tqdm.tqdm(iter_reconstruct_batches(train_loader), total=len(train_loader), leave=True)
            for idx, (d, _) in enumerate(loop):
                d = d.to(self.device)
                ae1s, ae2s, ae2ae1s = self.model(d)
                d_flat = d.view(d.shape[0], self.input_dim * self.seq_len)

                l1 = (1 / n_weight) * self.criterion(ae1s, d_flat) + (1 - 1 / n_weight) * self.criterion(ae2ae1s, d_flat)
                l2 = (1 / n_weight) * self.criterion(ae2s, d_flat) - (1 - 1 / n_weight) * self.criterion(ae2ae1s, d_flat)
                loss = torch.mean(l1 + l2)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                avg_loss += loss.item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=avg_loss / (idx + 1))

            self.scheduler.step()
            avg_loss /= max(len(train_loader), 1)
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
        scores = []
        with torch.no_grad():
            loop = tqdm.tqdm(iter_reconstruct_batches(test_loader), total=len(test_loader), leave=True)
            for idx, (d, _) in enumerate(loop):
                d = d.to(self.device)
                ae1, ae2, ae2ae1 = self.model(d)
                d_flat = d.view(d.shape[0], self.input_dim * self.seq_len)
                loss = 0.1 * self.criterion(ae1, d_flat) + 0.9 * self.criterion(ae2ae1, d_flat)
                loss = loss.view(d.shape[0], self.seq_len, self.input_dim).mean(dim=-1)
                scores.append(loss.cpu())
                loop.set_description("Testing Phase")
        scores = torch.cat(scores, dim=0).numpy()
        self.__anomaly_score = scores
        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)
        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        self.model.eval()
        o_list, r_list, s_list = [], [], []
        with torch.no_grad():
            for batch_x, _ in iter_reconstruct_batches(loader):
                batch_x_gpu = batch_x.float().to(self.device)
                bs = batch_x_gpu.shape[0]
                ae1, _, ae2ae1 = self.model(batch_x_gpu)
                d_flat = batch_x_gpu.view(bs, self.input_dim * self.seq_len)
                score_flat = 0.1 * self.criterion(ae1, d_flat) + 0.9 * self.criterion(ae2ae1, d_flat)
                score = score_flat.view(bs, self.seq_len, self.input_dim).mean(dim=-1)
                # Use ae1 as "reconstruction" output
                recon = ae1.view(bs, self.seq_len, self.input_dim)
                o_list.append(batch_x.cpu().numpy())
                r_list.append(recon.cpu().numpy())
                s_list.append(score.cpu().numpy())
        return reconstruction_array(loader,
            np.concatenate(o_list, axis=0),
            np.concatenate(r_list, axis=0),
            np.concatenate(s_list, axis=0))

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def param_statistic(self, save_file: str):
        pass
