#!/usr/bin/env python3
"""
Train a lightweight model to predict PatchTST's per-point MAE,
and use the predicted MAE directly as anomaly score.

Pipeline:
  1. Run PatchTST → get y_hat on train+test
  2. Train a small model: raw_input → predict MAE = |y - y_hat|
  3. On test set: predicted MAE → anomaly score
  4. Compare VUS-PR: (a) raw MAE, (b) predicted MAE, (c) Gaussian-smoothed raw MAE

Usage:
  python baselines/experiments/error_predictor.py --max_datasets 3 --device cuda
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from baselines.dataloader import create_dataloaders
from baselines.bridge import iter_reconstruct_batches
from baselines.models.PatchTST import PatchTST
from baselines.metrics import compute_vus_pr
from scipy.ndimage import gaussian_filter1d


# ── Lightweight error predictor ──────────────────────────────────────

class ErrorPredictor(nn.Module):
    """Small Conv1D model: raw input → predicted MAE between PatchTST and ground truth."""

    def __init__(self, seq_len=64, input_dim=1, hidden=32, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2)
        self.conv3 = nn.Conv1d(hidden, 1, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)

    def forward(self, x):
        # x: [B, L, D] → [B, D, L]
        x = x.permute(0, 2, 1)
        x = F.gelu(self.bn1(self.conv1(x)))
        x = F.gelu(self.bn2(self.conv2(x)))
        x = self.conv3(x)  # [B, 1, L]
        x = torch.abs(x)    # MAE is non-negative
        return x.permute(0, 2, 1)  # [B, L, 1]


def train_error_predictor(model, train_x, train_target, epochs=30, lr=1e-3,
                          batch_size=128, device='cpu', patience=5):
    """Train the error predictor. train_target = MAE between PatchTST and ground truth."""
    model = model.to(device)
    train_x = train_x.to(device)
    train_target = train_target.to(device)

    # Split train/val
    n = len(train_x)
    n_val = max(int(n * 0.2), 1)
    n_train = n - n_val
    indices = torch.randperm(n)
    ds_train = TensorDataset(train_x[indices[:n_train]], train_target[indices[:n_train]])
    ds_val = TensorDataset(train_x[indices[n_train:]], train_target[indices[n_train:]])
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, drop_last=False)
    loader_val = DataLoader(ds_val, batch_size=batch_size * 2, shuffle=False, drop_last=False)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    best_val = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, bt in loader_train:
            optimizer.zero_grad()
            loss = criterion(model(bx), bt)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(len(loader_train), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, bt in loader_val:
                val_loss += criterion(model(bx), bt).item()
        val_loss /= max(len(loader_val), 1)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# ── Pipeline ─────────────────────────────────────────────────────────

def run_on_dataset(dataset_name, processed_dir, args):
    device = args.device

    # 1. Train PatchTST and collect reconstructions
    model_kwargs = dict(
        d_model=32, n_heads=4, d_ff=64, dropout=0.1, factor=3,
        activation='gelu', e_layers=1, patch_len=8, stride=4,
        lr=1e-4, features='M', lradj='type1',
        early_stopping=args.early_stopping, patience=args.patience,
    )
    patchtst = PatchTST(
        seq_len=args.seq_len, input_dim=1,
        epochs=args.pt_epochs, batch_size=args.batch_size,
        use_cuda=(device == 'cuda'), **model_kwargs,
    )

    train_ds, train_loader, test_ds, test_loader = create_dataloaders(
        processed_dir, dataset_name,
        seq_len=args.seq_len, stride=1, pred_len=0,
        batch_size=args.batch_size, test_batch_size=args.batch_size * 2,
        device=device,
    )

    print(f"  Training PatchTST...")
    patchtst.fit(train_loader)

    print(f"  Extracting reconstructions...")
    patchtst.model.eval()
    train_xs, train_yhats, test_xs, test_yhats = [], [], [], []
    test_labels_list = []

    with torch.no_grad():
        for batch_x, _ in iter_reconstruct_batches(train_loader):
            batch_x = batch_x.float().to(device)
            y_hat = patchtst.model(batch_x)
            train_xs.append(batch_x.cpu())
            train_yhats.append(y_hat.cpu())

        for batch_x, _ in iter_reconstruct_batches(test_loader):
            batch_x = batch_x.float().to(device)
            y_hat = patchtst.model(batch_x)
            test_xs.append(batch_x.cpu())
            test_yhats.append(y_hat.cpu())

        for batch in test_loader:
            test_labels_list.append(batch['label'].cpu())

    train_x_all = torch.cat(train_xs, dim=0)
    train_yhat_all = torch.cat(train_yhats, dim=0)
    test_x_all = torch.cat(test_xs, dim=0)
    test_yhat_all = torch.cat(test_yhats, dim=0)
    test_labels_all = torch.cat(test_labels_list, dim=0)

    # Raw MAE for evaluation baseline
    train_mae = torch.abs(train_x_all - train_yhat_all)  # [N, L, D]
    test_mae = torch.abs(test_x_all - test_yhat_all)
    raw_score = torch.mean(test_mae, dim=-1).numpy()  # [N, L]

    # Apply Gaussian smoothing to training MAE as the prediction target.
    # The predictor learns the denoised anomaly pattern, not point-wise noise.
    train_mae_np = train_mae.numpy()  # [N, L, D]
    train_mae_smooth = np.zeros_like(train_mae_np)
    for i in range(train_mae_np.shape[0]):
        for d in range(train_mae_np.shape[2]):
            train_mae_smooth[i, :, d] = gaussian_filter1d(train_mae_np[i, :, d], sigma=args.target_sigma)
    train_mae_smooth = torch.from_numpy(train_mae_smooth).float()

    # 2. Train error predictor on smoothed MAE
    print(f"  Training error predictor (target: smoothed MAE, σ={args.target_sigma})...")
    predictor = ErrorPredictor(seq_len=args.seq_len, input_dim=1, hidden=32)
    predictor = train_error_predictor(
        predictor, train_x_all, train_mae_smooth,
        epochs=args.ep_epochs, lr=args.ep_lr,
        batch_size=args.batch_size, device=device,
        patience=args.patience,
    )

    # 3. Predict MAE on test (predictor outputs denoised MAE directly)
    print(f"  Predicting on test set...")
    predictor.eval()
    test_pred_list = []
    with torch.no_grad():
        n_test = len(test_x_all)
        for i in range(0, n_test, args.batch_size * 2):
            end = min(i + args.batch_size * 2, n_test)
            bx = test_x_all[i:end].to(device)
            pred = predictor(bx).cpu()  # [B, L, 1]
            test_pred_list.append(pred.squeeze(-1))  # [B, L]

    pred_score = torch.cat(test_pred_list, dim=0).numpy()  # [N, L]

    # 4. Build score dataframe and evaluate
    def build_score_df(score_2d, test_loader):
        # Flatten sliding windows back to per-timestep scores
        # score_2d: [N, L]  where N = num windows
        seq_len = score_2d.shape[1]
        stride = test_loader.dataset.stride if hasattr(test_loader.dataset, 'stride') else 1
        n = test_loader.dataset.data.shape[0]
        score_sum = np.zeros(n)
        score_count = np.zeros(n)
        labels = test_loader.dataset.labels.cpu().numpy()

        for idx in range(len(score_2d)):
            s = idx * stride
            e = s + seq_len
            if e > n:
                e = n
                s = max(0, n - seq_len)
            score_sum[s:e] += score_2d[idx][:e - s]
            score_count[s:e] += 1

        score_count[score_count == 0] = 1
        avg_score = score_sum / score_count
        return pd.DataFrame({'id': np.arange(n), 'y_true': labels, 'score': avg_score})

    # Raw MAE score
    df_raw = build_score_df(raw_score, test_loader)
    vus_raw = compute_vus_pr(df_raw['y_true'].values, df_raw['score'].values)
    print(f"  Raw MAE       VUS-PR = {vus_raw:.4f}")

    # Predicted MAE score
    df_pred = build_score_df(pred_score, test_loader)
    vus_pred = compute_vus_pr(df_pred['y_true'].values, df_pred['score'].values)
    print(f"  Predicted MAE  VUS-PR = {vus_pred:.4f}")

    # Gaussian-smoothed raw MAE (best post-hoc baseline)
    smooth_scores = {}
    best_smooth_vus = 0
    best_smooth_sigma = 0
    for sigma in [1, 2, 5, 10, 20, 30]:
        sc = gaussian_filter1d(df_raw['score'].values, sigma=sigma)
        v = compute_vus_pr(df_raw['y_true'].values, sc)
        smooth_scores[sigma] = v
        if v > best_smooth_vus:
            best_smooth_vus = v
            best_smooth_sigma = sigma
    print(f"  Raw+Gaussian(σ={best_smooth_sigma}) VUS-PR = {best_smooth_vus:.4f}")

    return {
        'dataset': dataset_name,
        'vus_raw': vus_raw,
        'vus_pred': vus_pred,
        'vus_smooth_best': best_smooth_vus,
        'best_sigma': best_smooth_sigma,
        'smooth_details': smooth_scores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='contamination_analysis/processed_u')
    parser.add_argument('--target_file', type=str, default='target_datasets.txt')
    parser.add_argument('--output_dir', type=str, default='baselines/results/error_predictor')
    parser.add_argument('--max_datasets', type=int, default=3)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--pt_epochs', type=int, default=30, help='PatchTST training epochs')
    parser.add_argument('--ep_epochs', type=int, default=30, help='Error predictor training epochs')
    parser.add_argument('--ep_lr', type=float, default=1e-3)
    parser.add_argument('--target_sigma', type=float, default=10.0,
                        help='Gaussian sigma for smoothing training MAE targets')
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.target_file) as f:
        targets = [line.strip() for line in f if line.strip()]
    if args.max_datasets:
        targets = targets[:args.max_datasets]

    print(f"{'='*80}")
    print(f"Error predictor experiment on {len(targets)} datasets")
    print(f"{'='*80}\n")

    all_results = []
    for ds in targets:
        print(f"\n{'='*60}")
        print(f"  {ds}")
        print(f"{'='*60}")
        try:
            result = run_on_dataset(ds, args.processed_dir, args)
            all_results.append(result)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    summary_df = pd.DataFrame(all_results)
    print(summary_df[['dataset', 'vus_raw', 'vus_pred', 'vus_smooth_best', 'best_sigma']].to_string(
        index=False, float_format=lambda x: f'{x:.4f}'
    ))

    if len(all_results) > 0:
        print(f"\n  Mean VUS-PR:")
        print(f"    Raw MAE:           {summary_df['vus_raw'].mean():.4f}")
        print(f"    Predicted MAE:     {summary_df['vus_pred'].mean():.4f}")
        print(f"    Raw + Gaussian:    {summary_df['vus_smooth_best'].mean():.4f}")

    summary_df.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
