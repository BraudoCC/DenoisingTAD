#!/usr/bin/env python3
"""
Learnable temporal score aggregator.

Train a lightweight Conv1D kernel that maps per-point reconstruction error
to a smoothed anomaly score. The kernel is trained on normal (train) data
to imitate Gaussian smoothing, but can potentially learn data-adaptive weights.

Gradient flow: error.detach() → Aggregator → score → loss (更新 kernel 权重)
                                                    ↑
                                            reconst 模型不受影响

Usage:
  python baselines/experiments/score_aggregator.py --max_datasets 3 --device cuda
"""

import os, sys, argparse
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


# ── Score Aggregator ─────────────────────────────────────────────────

class ScoreAggregator(nn.Module):
    """
    Learnable temporal smoothing via Conv1D.
    Single conv kernel: takes per-point error, outputs smoothed score.
    """

    def __init__(self, kernel_size=21):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        # Initialize close to Gaussian (σ ≈ kernel_size/6)
        with torch.no_grad():
            t = torch.linspace(-3, 3, kernel_size)
            gauss = torch.exp(-t ** 2 / 2)
            self.conv.weight.copy_(gauss.view(1, 1, -1))
            self.conv.weight /= self.conv.weight.sum()

    def forward(self, error):
        # error: [N, T] or [N, 1, T]
        if error.dim() == 2:
            error = error.unsqueeze(1)
        return self.conv(error).squeeze(1)  # [N, T]

    def get_kernel(self):
        """Return kernel as numpy array for inspection."""
        return self.conv.weight.detach().cpu().numpy().flatten()


# ── Pipeline ─────────────────────────────────────────────────────────

def run_on_dataset(dataset_name, processed_dir, args):
    device = args.device

    # 1. Train PatchTST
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

    # 2. Extract per-point errors on train and test (DETACHED from graph)
    print(f"  Extracting reconstruction errors...")
    patchtst.model.eval()
    train_errors = []   # [N_win, L]
    test_errors = []

    with torch.no_grad():
        for batch_x, _ in iter_reconstruct_batches(train_loader):
            batch_x = batch_x.float().to(device)
            y_hat = patchtst.model(batch_x)
            err = torch.mean((batch_x - y_hat) ** 2, dim=-1)  # [B, L]
            train_errors.append(err.cpu())

        for batch_x, _ in iter_reconstruct_batches(test_loader):
            batch_x = batch_x.float().to(device)
            y_hat = patchtst.model(batch_x)
            err = torch.mean((batch_x - y_hat) ** 2, dim=-1)
            test_errors.append(err.cpu())

    train_err = torch.cat(train_errors, dim=0)  # [N_train, L]
    test_err = torch.cat(test_errors, dim=0)    # [N_test, L]

    # 3. Build training target: Gaussian-smoothed error (on train set)
    print(f"  Building Gaussian-smoothed targets (σ={args.target_sigma})...")
    train_err_np = train_err.numpy()
    train_target = np.zeros_like(train_err_np)
    for i in range(train_err_np.shape[0]):
        train_target[i] = gaussian_filter1d(train_err_np[i], sigma=args.target_sigma)
    train_target = torch.from_numpy(train_target).float()

    # 4. Train score aggregator
    print(f"  Training score aggregator (kernel_size={args.kernel_size})...")
    aggregator = ScoreAggregator(kernel_size=args.kernel_size).to(device)
    print(f"    Initial kernel: {aggregator.get_kernel()[:7]}...")

    # Normalize inputs and targets for stable training
    train_err_mean = train_err.mean().item()
    train_err_std = train_err.std().item() + 1e-8

    optimizer = optim.Adam(aggregator.parameters(), lr=args.agg_lr)
    criterion = nn.MSELoss()

    # Split train/val
    n = len(train_err)
    n_val = max(int(n * 0.2), 1)
    indices = torch.randperm(n)
    tr_idx, val_idx = indices[:n - n_val], indices[n - n_val:]

    best_val = float('inf')
    best_weights = None
    no_improve = 0

    for epoch in range(1, args.agg_epochs + 1):
        aggregator.train()
        # Train on batches
        perm = torch.randperm(len(tr_idx))
        train_loss = 0.0
        n_batches = 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size].tolist()
            bx = train_err[tr_idx][idx].to(device)
            bt = train_target[tr_idx][idx].to(device)
            optimizer.zero_grad()
            out = aggregator(bx)
            loss = criterion(out, bt)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1

        # Validation
        aggregator.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in range(0, n_val, args.batch_size * 2):
                end = min(i + args.batch_size * 2, n_val)
                bx = train_err[val_idx][i:end].to(device)
                bt = train_target[val_idx][i:end].to(device)
                val_loss += criterion(aggregator(bx), bt).item()
        val_loss /= max((n_val + args.batch_size * 2 - 1) // (args.batch_size * 2), 1)

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_weights = {k: v.cpu().clone() for k, v in aggregator.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= args.patience:
            break

    if best_weights is not None:
        aggregator.load_state_dict(best_weights)

    print(f"    Learned kernel:  {aggregator.get_kernel()[:7]}...")
    print(f"    Initial σ_equiv ≈ {args.kernel_size / 6:.1f},  Target σ = {args.target_sigma}")

    # 5. Apply aggregator on test set
    print(f"  Computing test scores...")
    aggregator.eval()
    test_pred_list = []
    with torch.no_grad():
        for i in range(0, len(test_err), args.batch_size * 2):
            end = min(i + args.batch_size * 2, len(test_err))
            bx = test_err[i:end].to(device)
            out = aggregator(bx)
            test_pred_list.append(out.cpu())
    agg_score = torch.cat(test_pred_list, dim=0).numpy()  # [N_test, L]
    raw_score = test_err.numpy()

    # 6. Build score dataframes and evaluate
    def build_score_df(score_2d, loader):
        seq_len = score_2d.shape[1]
        stride = 1
        n = loader.dataset.data.shape[0]
        score_sum = np.zeros(n)
        score_count = np.zeros(n)
        labels = loader.dataset.labels.cpu().numpy()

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

    # Raw score
    df_raw = build_score_df(raw_score, test_loader)
    vus_raw = compute_vus_pr(df_raw['y_true'].values, df_raw['score'].values)

    # Aggregated score
    df_agg = build_score_df(agg_score, test_loader)
    vus_agg = compute_vus_pr(df_agg['y_true'].values, df_agg['score'].values)

    # Gaussian baselines
    smooth_vus = {}
    best_sigma, best_vus = 0, 0
    for sigma in [1, 2, 5, 10, 20, 30]:
        sc = gaussian_filter1d(df_raw['score'].values, sigma=sigma)
        v = compute_vus_pr(df_raw['y_true'].values, sc)
        smooth_vus[sigma] = v
        if v > best_vus:
            best_vus = v
            best_sigma = sigma

    print(f"  Raw MSE score:          VUS-PR = {vus_raw:.4f}")
    print(f"  Aggregated score:       VUS-PR = {vus_agg:.4f}")
    print(f"  Raw + Gaussian(σ={best_sigma}):  VUS-PR = {best_vus:.4f}")

    return {
        'dataset': dataset_name,
        'vus_raw': vus_raw,
        'vus_agg': vus_agg,
        'vus_gaussian_best': best_vus,
        'best_gaussian_sigma': best_sigma,
        'learned_kernel': aggregator.get_kernel().tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='contamination_analysis/processed_u')
    parser.add_argument('--target_file', type=str, default='target_datasets.txt')
    parser.add_argument('--output_dir', type=str, default='baselines/results/score_aggregator')
    parser.add_argument('--max_datasets', type=int, default=3)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--pt_epochs', type=int, default=20)
    parser.add_argument('--agg_epochs', type=int, default=50)
    parser.add_argument('--agg_lr', type=float, default=1e-3)
    parser.add_argument('--kernel_size', type=int, default=21)
    parser.add_argument('--target_sigma', type=float, default=30.0,
                        help='Gaussian sigma for training target')
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.target_file) as f:
        targets = [line.strip() for line in f if line.strip()]
    if args.max_datasets:
        targets = targets[:args.max_datasets]

    print(f"\n{'='*80}")
    print(f"Score Aggregator experiment on {len(targets)} datasets")
    print(f"  Kernel size: {args.kernel_size}, Target sigma: {args.target_sigma}")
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
    cols = ['dataset', 'vus_raw', 'vus_agg', 'vus_gaussian_best']
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    if len(all_results):
        print(f"\n  Mean VUS-PR:")
        print(f"    Raw MSE:            {summary_df['vus_raw'].mean():.4f}")
        print(f"    Aggregated:         {summary_df['vus_agg'].mean():.4f}")
        print(f"    Gaussian best:      {summary_df['vus_gaussian_best'].mean():.4f}")

    summary_df.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
