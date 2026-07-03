"""
AnomalyTransformer: Anomaly Detection in Time Series via Association Discrepancy (ICLR 2022).
Score = softmax(-series_loss - prior_loss) * per-point reconstruction MSE.
"""

import math
import os
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
import tqdm

from baselines.bridge import iter_reconstruct_batches, sequence_score_frame, reconstruction_array
from baselines.torch_utils import get_device


# ── Attention Components ──────────────────────────────────────────────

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

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        padding = 1
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=padding,
                                    padding_mode='circular', bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


def my_kl_loss(p, q):
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


class AnomalyAttention(nn.Module):
    def __init__(self, win_size: int, scale=None, attention_dropout: float = 0.0, output_attention: bool = False):
        super().__init__()
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.register_buffer("distances", torch.zeros(win_size, win_size))
        for i in range(win_size):
            for j in range(win_size):
                self.distances[i][j] = abs(i - j)

    def forward(self, queries, keys, values, sigma, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1.0 / math.sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attn = scale * scores

        sigma = sigma.transpose(1, 2)
        sigma = torch.sigmoid(sigma * 5) + 1e-5
        sigma = torch.pow(3, sigma) - 1
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, L)
        prior = 1.0 / (math.sqrt(2 * math.pi) * sigma) * torch.exp(
            -self.distances.unsqueeze(0).unsqueeze(0) ** 2 / (2 * sigma ** 2))

        series = self.dropout(torch.softmax(attn, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", series, values)
        if self.output_attention:
            return V.contiguous(), series, prior, sigma
        return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model: int, n_heads: int):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        sigma = self.sigma_projection(queries.view(B, L, -1)).view(B, L, H)
        out, series, prior, sigma = self.inner_attention(queries, keys, values, sigma, attn_mask)
        return self.out_projection(out.view(B, L, -1)), series, prior, sigma


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, series, prior, sigma = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        y = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), series, prior, sigma


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        series_list, prior_list, sigma_list = [], [], []
        for attn_layer in self.attn_layers:
            x, series, prior, sigma = attn_layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)
        if self.norm is not None:
            x = self.norm(x)
        return x, series_list, prior_list, sigma_list


# ── Transformer Model ─────────────────────────────────────────────────

class AnomalyTransformerModel(nn.Module):
    def __init__(self, win_size: int, enc_in: int, c_out: int, d_model: int = 512,
                 n_heads: int = 8, e_layers: int = 3, d_ff: int = 512,
                 dropout: float = 0.0, activation: str = 'gelu', output_attention: bool = True):
        super().__init__()
        self.output_attention = output_attention
        self.embedding = DataEmbedding(enc_in, d_model, dropout)
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(
                    AnomalyAttention(win_size, attention_dropout=dropout, output_attention=output_attention),
                    d_model, n_heads),
                d_model, d_ff, dropout=dropout, activation=activation)
             for _ in range(e_layers)],
            norm_layer=nn.LayerNorm(d_model))
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        enc_out = self.projection(enc_out)
        if self.output_attention:
            return enc_out, series, prior, sigmas
        return enc_out


# ── Trainer / Wrapper ─────────────────────────────────────────────────

class AnomalyTransformer:
    def __init__(
        self,
        seq_len: int = 100,
        input_dim: int = 1,
        epochs: int = 10,
        batch_size: int = 128,
        lr: float = 1e-4,
        patience: int = 7,
        early_stopping: bool = False,
        features: str = "M",
        lradj: str = "type1",
        validation_size: float = 0.2,
        k: int = 3,
        use_cuda: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.k = k
        self.features = features
        self.validation_size = validation_size

        self.__anomaly_score = None
        self.save_path = None

        self.cuda = use_cuda and torch.cuda.is_available()
        self.device = get_device(self.cuda)

        self.model = AnomalyTransformerModel(
            win_size=self.seq_len, enc_in=self.input_dim, c_out=self.input_dim,
            e_layers=3).float().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        self.criterion_reduce = nn.MSELoss(reduction='none')

        # Simple early stopping counter
        self.patience = patience
        self.best_loss = None
        self.counter = 0
        self.early_stop_flag = False

        self.checkpoint_dir = None
        self.input_shape = (self.batch_size, self.seq_len, self.input_dim)

    def fit(self, train_loader):
        self.checkpoint_dir = tempfile.mkdtemp(prefix='anotrans_ckpt_')
        self.best_loss = None
        self.counter = 0
        self.early_stop_flag = False
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            loss1_list = []
            loop = tqdm.tqdm(iter_reconstruct_batches(train_loader), total=len(train_loader), leave=True)
            for i, (input_data, _) in enumerate(loop):
                self.optimizer.zero_grad()
                input_data = input_data.float().to(self.device)
                output, series, prior, _ = self.model(input_data)

                series_loss = 0.0
                prior_loss = 0.0
                for u in range(len(prior)):
                    series_loss += (torch.mean(my_kl_loss(series[u], (
                        prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach()))
                        + torch.mean(my_kl_loss((prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach(), series[u])))
                    prior_loss += (torch.mean(my_kl_loss((prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)), series[u].detach()))
                        + torch.mean(my_kl_loss(series[u].detach(), (prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)))))
                series_loss = series_loss / len(prior)
                prior_loss = prior_loss / len(prior)

                rec_loss = self.criterion(output, input_data)
                loss1 = rec_loss - self.k * series_loss
                loss2 = rec_loss + self.k * prior_loss

                loss1.backward(retain_graph=True)
                loss2.backward()
                self.optimizer.step()
                loss1_list.append(loss1.item())
                loop.set_description(f"Training Epoch [{epoch + 1}/{self.epochs}]")
                loop.set_postfix(loss1=loss1.item(), loss2=loss2.item())

            avg_loss = float(np.mean(loss1_list)) if loss1_list else 0.0
            print(f"Epoch {epoch + 1}: loss1={avg_loss:.6f}")

            # Early stopping
            if self.best_loss is None or avg_loss < self.best_loss - 1e-6:
                self.best_loss = avg_loss
                self.counter = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            # LR decay
            lr = self.lr * (0.5 ** (epoch // 1))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print("Loaded best checkpoint")

    def decision_function(self, test_loader):
        self.model.eval()
        temperature = 50
        attens_energy = []
        with torch.no_grad():
            loop = tqdm.tqdm(iter_reconstruct_batches(test_loader), total=len(test_loader), leave=True)
            for i, (input_data, _) in enumerate(loop):
                input_data = input_data.float().to(self.device)
                output, series, prior, _ = self.model(input_data)

                loss = torch.mean(self.criterion_reduce(input_data, output), dim=-1)
                series_loss = 0.0
                prior_loss = 0.0
                for u in range(len(prior)):
                    if u == 0:
                        series_loss = my_kl_loss(series[u], (prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach()) * temperature
                        prior_loss = my_kl_loss((prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)), series[u].detach()) * temperature
                    else:
                        series_loss += my_kl_loss(series[u], (prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach()) * temperature
                        prior_loss += my_kl_loss((prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)), series[u].detach()) * temperature
                metric = torch.softmax((-series_loss - prior_loss), dim=-1)
                cri = (metric * loss).detach().cpu().numpy()
                attens_energy.append(cri)
                loop.set_description("Testing Phase")

        scores = np.concatenate(attens_energy, axis=0)
        self.__anomaly_score = scores
        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)
        return sequence_score_frame(test_loader, self.__anomaly_score)

    def get_reconstruction_array(self, loader):
        self.model.eval()
        temperature = 50
        o_list, r_list, s_list = [], [], []
        with torch.no_grad():
            for input_data, _ in iter_reconstruct_batches(loader):
                input_data_gpu = input_data.float().to(self.device)
                output, series, prior, _ = self.model(input_data_gpu)
                loss = torch.mean(self.criterion_reduce(input_data_gpu, output), dim=-1)
                series_loss = 0.0
                prior_loss = 0.0
                for u in range(len(prior)):
                    if u == 0:
                        series_loss = my_kl_loss(series[u], (prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach()) * temperature
                        prior_loss = my_kl_loss((prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)), series[u].detach()) * temperature
                    else:
                        series_loss += my_kl_loss(series[u], (prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)).detach()) * temperature
                        prior_loss += my_kl_loss((prior[u] / torch.unsqueeze(
                            torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1, self.seq_len)), series[u].detach()) * temperature
                metric = torch.softmax((-series_loss - prior_loss), dim=-1)
                score = (metric * loss)
                o_list.append(input_data.cpu().numpy())
                r_list.append(output.cpu().numpy())
                s_list.append(score.cpu().numpy())
        return reconstruction_array(loader,
            np.concatenate(o_list, axis=0),
            np.concatenate(r_list, axis=0),
            np.concatenate(s_list, axis=0))

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def param_statistic(self, save_file: str):
        try:
            import torchinfo
        except ImportError:
            return
        model_stats = torchinfo.summary(self.model, input_size=self.input_shape, verbose=0)
        with open(save_file, "w") as f:
            f.write(str(model_stats))
