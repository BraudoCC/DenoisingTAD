#!/usr/bin/env python3
"""
Self-supervised score aggregator — no Gaussian target needed.

Architecture: Conv1D kernel with softmax constraint (sum=1 → energy-preserving).
Objective: minimize Total-Variation of the output score on normal (train) data.

The kernel redistributes error energy from spikes into surrounding timesteps,
naturally producing segment-level anomaly scores without any post-hoc smoothing.

Usage:
  python baselines/experiments/score_aggregator_v2.py --max_datasets 3 --device cuda
"""

import os, sys, argparse, importlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from baselines.dataloader import create_dataloaders
from baselines.bridge import iter_reconstruct_batches
from baselines.metrics import compute_vus_pr
from scipy.ndimage import gaussian_filter1d


def get_model_class(model_name):
    """Dynamically import model class from baselines.models."""
    module = importlib.import_module(f'baselines.models.{model_name}')
    return getattr(module, model_name)


# ── Self-supervised Score Aggregator ──────────────────────────────────

class EnergyPreservingAggregator(nn.Module):
    """
    Conv1D with softmax kernel (sum=1).
    Preserves total energy while redistributing it across time.
    TV minimization pushes the kernel to spread spikes into smooth segments.
    """

    def __init__(self, kernel_size=41, init_width=3.0):
        super().__init__()
        self.kernel_size = kernel_size
        # Raw log-weights — softmax ensures sum=1 (energy-preserving)
        self.raw_weight = nn.Parameter(torch.zeros(kernel_size))
        # Initialize close to Gaussian
        with torch.no_grad():
            t = torch.linspace(-init_width, init_width, kernel_size)
            gauss = torch.exp(-t ** 2 / 2)
            gauss = gauss / gauss.sum()
            # Convert to logits for softmax
            self.raw_weight.copy_(torch.log(gauss + 1e-8))

    def get_kernel(self):
        return F.softmax(self.raw_weight, dim=0)

    def forward(self, error):
        # error: [N, T]
        kernel = self.get_kernel().view(1, 1, -1)  # [1, 1, K]
        if error.dim() == 2:
            error = error.unsqueeze(1)  # [N, 1, T]
        pad = self.kernel_size // 2
        return F.conv1d(error, kernel, padding=pad).squeeze(1)  # [N, T]


# ── Pipeline: Reuse existing results (no model retraining) ───────────

def run_on_dataset_reuse(dataset_name, result_dir, args):
    """Use saved train_recon.csv / test_recon.csv to skip model training."""
    import pandas as pd
    device = args.device

    ds_dir = os.path.join(result_dir, dataset_name)
    train_path = os.path.join(ds_dir, 'train_recon.csv')
    test_path = os.path.join(ds_dir, 'test_recon.csv')
    scores_path = os.path.join(ds_dir, 'scores.csv')

    for p in [train_path, test_path, scores_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}")

    # Load per-timestep errors
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    scores_df = pd.read_csv(scores_path)

    # Use the model's original anomaly score (matches baseline VUS-PR exactly).
    # Using (original-reconstructed)^2 would understate the error because
    # 'reconstructed' is averaged over overlapping windows (Jensen gap).
    train_err_1d = train_df['score'].values
    test_err_1d = test_df['score'].values
    y_true = scores_df['y_true'].values

    # Create sliding windows (stride=1) to match per-window training format
    L = args.seq_len

    def to_windows(err_1d):
        n = len(err_1d) - L + 1
        if n <= 0:
            raise ValueError(f"Data length {len(err_1d)} < seq_len {L}")
        stride = max(1, len(err_1d) // 50000)  # limit to ~50k windows
        idx = np.arange(0, n, stride)
        windows = np.zeros((len(idx), L), dtype=np.float32)
        for i, s in enumerate(idx):
            windows[i] = err_1d[s:s + L]
        return torch.from_numpy(windows), stride

    print(f"  Creating windows (seq_len={L})...")
    train_err, train_stride = to_windows(train_err_1d)
    test_err, test_stride = to_windows(test_err_1d)
    print(f"  Train windows: {train_err.shape[0]}, Test windows: {test_err.shape[0]}")

    # 3. Train aggregator on normal data
    print(f"  Training aggregator (self-supervised, kernel={args.kernel_size})...")
    aggregator = EnergyPreservingAggregator(
        kernel_size=args.kernel_size, init_width=args.init_width
    ).to(device)

    n = len(train_err)
    n_val = max(int(n * 0.2), 1)
    indices = torch.randperm(n)
    tr_idx, val_idx = indices[:n - n_val], indices[n - n_val:]

    optimizer = optim.Adam(aggregator.parameters(), lr=args.agg_lr)

    def compute_tv(x):
        return torch.mean(torch.abs(x[:, 1:] - x[:, :-1]))

    best_val = float('inf')
    best_weights = None
    no_improve = 0

    for epoch in range(1, args.agg_epochs + 1):
        aggregator.train()
        perm = torch.randperm(len(tr_idx))
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size].tolist()
            bx = train_err[tr_idx][idx].to(device)
            optimizer.zero_grad()
            tv = compute_tv(aggregator(bx))
            tv.backward()
            optimizer.step()

        aggregator.eval()
        val_tv = 0.0
        n_vb = 0
        with torch.no_grad():
            for i in range(0, n_val, args.batch_size * 2):
                end = min(i + args.batch_size * 2, n_val)
                bx = train_err[val_idx][i:end].to(device)
                val_tv += compute_tv(aggregator(bx)).item()
                n_vb += 1
        val_tv /= max(n_vb, 1)

        if val_tv < best_val - 1e-8:
            best_val = val_tv
            best_weights = {k: v.cpu().clone() for k, v in aggregator.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= args.patience:
            break

    if best_weights is not None:
        aggregator.load_state_dict(best_weights)

    kernel = aggregator.get_kernel().detach().cpu().numpy()
    t = np.arange(len(kernel)) - len(kernel) // 2
    sigma_eff = np.sqrt(np.sum(kernel * t ** 2))
    print(f"    Learned kernel σ_eff ≈ {sigma_eff:.1f}")

    # 4. Apply aggregator to test windows
    aggregator.eval()
    agg_windows = []
    with torch.no_grad():
        for i in range(0, len(test_err), args.batch_size * 2):
            end = min(i + args.batch_size * 2, len(test_err))
            bx = test_err[i:end].to(device)
            agg_windows.append(aggregator(bx).cpu())
    agg_windows = torch.cat(agg_windows, dim=0).numpy()

    # Aggregate windows back to per-timestep scores
    def windows_to_points(windows, stride, n_points):
        score_sum = np.zeros(n_points)
        score_count = np.zeros(n_points)
        for i in range(len(windows)):
            s = i * stride
            e = s + L
            if e > n_points:
                e = n_points
                s = max(0, n_points - L)
            score_sum[s:e] += windows[i][:e - s]
            score_count[s:e] += 1
        score_count[score_count == 0] = 1
        return score_sum / score_count

    raw_per_point = windows_to_points(test_err.numpy(), test_stride, len(y_true))
    agg_per_point = windows_to_points(agg_windows, test_stride, len(y_true))

    vus_raw = compute_vus_pr(y_true, raw_per_point)
    vus_agg = compute_vus_pr(y_true, agg_per_point)

    # Gaussian baselines
    best_sigma, best_vus = 0, 0
    for sigma in [1, 2, 5, 10, 20, 30, 50]:
        sc = gaussian_filter1d(raw_per_point, sigma=sigma)
        v = compute_vus_pr(y_true, sc)
        if v > best_vus:
            best_vus = v
            best_sigma = sigma

    print(f"  Raw MSE:               VUS-PR = {vus_raw:.4f}")
    print(f"  Self-sup aggregator:   VUS-PR = {vus_agg:.4f}  (σ_eff={sigma_eff:.1f})")
    print(f"  Gaussian(σ={best_sigma}):        VUS-PR = {best_vus:.4f}")

    return {
        'dataset': dataset_name,
        'vus_raw': vus_raw,
        'vus_agg': vus_agg,
        'vus_gaussian_best': best_vus,
        'best_gaussian_sigma': best_sigma,
        'learned_sigma_eff': sigma_eff,
        'learned_kernel': kernel.tolist(),
    }


# ── Pipeline: Train from scratch ─────────────────────────────────────

def run_on_dataset(dataset_name, processed_dir, args, model_cls, model_kwargs):
    device = args.device

    # 1. Train model
    model = model_cls(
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

    print(f"  Training {model.__class__.__name__}...")
    model.fit(train_loader)

    # 2. Extract per-point errors (detached)
    print(f"  Extracting reconstruction errors...")
    model.model.eval()
    train_errors, test_errors = [], []

    with torch.no_grad():
        for batch_x, _ in iter_reconstruct_batches(train_loader):
            batch_x = batch_x.float().to(device)
            y_hat = model.model(batch_x)
            err = torch.mean((batch_x - y_hat) ** 2, dim=-1)
            train_errors.append(err.cpu())

        for batch_x, _ in iter_reconstruct_batches(test_loader):
            batch_x = batch_x.float().to(device)
            y_hat = model.model(batch_x)
            err = torch.mean((batch_x - y_hat) ** 2, dim=-1)
            test_errors.append(err.cpu())

    train_err = torch.cat(train_errors, dim=0)  # [N_train, L]
    test_err = torch.cat(test_errors, dim=0)

    # 3. Self-supervised training on normal data
    print(f"  Training aggregator (self-supervised, kernel={args.kernel_size})...")
    aggregator = EnergyPreservingAggregator(
        kernel_size=args.kernel_size, init_width=args.init_width
    ).to(device)

    print(f"    Init kernel (σ≈{args.init_width}):  "
          f"peak={aggregator.get_kernel().max().item():.4f}")

    n = len(train_err)
    n_val = max(int(n * 0.2), 1)
    indices = torch.randperm(n)
    tr_idx, val_idx = indices[:n - n_val], indices[n - n_val:]

    optimizer = optim.Adam(aggregator.parameters(), lr=args.agg_lr)

    def compute_tv(x):
        """Total Variation: mean absolute first-order difference."""
        return torch.mean(torch.abs(x[:, 1:] - x[:, :-1]))

    best_val = float('inf')
    best_weights = None
    no_improve = 0

    for epoch in range(1, args.agg_epochs + 1):
        aggregator.train()
        perm = torch.randperm(len(tr_idx))
        train_tv = 0.0
        n_batches = 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size].tolist()
            bx = train_err[tr_idx][idx].to(device)
            optimizer.zero_grad()
            out = aggregator(bx)
            tv = compute_tv(out)
            tv.backward()
            optimizer.step()
            train_tv += tv.item()
            n_batches += 1

        # Validation TV
        aggregator.eval()
        val_tv = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for i in range(0, n_val, args.batch_size * 2):
                end = min(i + args.batch_size * 2, n_val)
                bx = train_err[val_idx][i:end].to(device)
                out = aggregator(bx)
                val_tv += compute_tv(out).item()
                n_val_batches += 1
        val_tv /= max(n_val_batches, 1)

        if val_tv < best_val - 1e-8:
            best_val = val_tv
            best_weights = {k: v.cpu().clone() for k, v in aggregator.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= args.patience:
            break

    if best_weights is not None:
        aggregator.load_state_dict(best_weights)

    kernel = aggregator.get_kernel().detach().cpu().numpy()
    # Compute effective sigma (weighted std of kernel positions)
    t = np.arange(len(kernel)) - len(kernel) // 2
    mu = np.sum(t * kernel)
    sigma_eff = np.sqrt(np.sum(kernel * (t - mu) ** 2))
    print(f"    Learned kernel σ_eff ≈ {sigma_eff:.1f} (init={args.init_width})")
    print(f"    Peak: {kernel.max():.4f} (init={1/(args.kernel_size**0.5*2.5):.4f})")

    # 4. Apply aggregator on test
    aggregator.eval()
    test_pred_list = []
    with torch.no_grad():
        for i in range(0, len(test_err), args.batch_size * 2):
            end = min(i + args.batch_size * 2, len(test_err))
            bx = test_err[i:end].to(device)
            out = aggregator(bx)
            test_pred_list.append(out.cpu())
    agg_score = torch.cat(test_pred_list, dim=0).numpy()
    raw_score = test_err.numpy()

    # 5. Build score dataframes and evaluate
    def build_score_df(score_2d, loader):
        seq_len = score_2d.shape[1]
        n = loader.dataset.data.shape[0]
        score_sum = np.zeros(n)
        score_count = np.zeros(n)
        labels = loader.dataset.labels.cpu().numpy()
        for idx in range(len(score_2d)):
            s = idx
            e = s + seq_len
            if e > n:
                e = n
                s = max(0, n - seq_len)
            score_sum[s:e] += score_2d[idx][:e - s]
            score_count[s:e] += 1
        score_count[score_count == 0] = 1
        return pd.DataFrame({'id': np.arange(n), 'y_true': labels, 'score': score_sum / score_count})

    df_raw = build_score_df(raw_score, test_loader)
    vus_raw = compute_vus_pr(df_raw['y_true'].values, df_raw['score'].values)

    df_agg = build_score_df(agg_score, test_loader)
    vus_agg = compute_vus_pr(df_agg['y_true'].values, df_agg['score'].values)

    # Gaussian baselines
    best_sigma, best_vus = 0, 0
    for sigma in [1, 2, 5, 10, 20, 30, 50]:
        sc = gaussian_filter1d(df_raw['score'].values, sigma=sigma)
        v = compute_vus_pr(df_raw['y_true'].values, sc)
        if v > best_vus:
            best_vus = v
            best_sigma = sigma

    print(f"  Raw MSE:               VUS-PR = {vus_raw:.4f}")
    print(f"  Self-sup aggregator:   VUS-PR = {vus_agg:.4f}  (σ_eff={sigma_eff:.1f})")
    print(f"  Gaussian(σ={best_sigma}):        VUS-PR = {best_vus:.4f}")

    return {
        'dataset': dataset_name,
        'vus_raw': vus_raw,
        'vus_agg': vus_agg,
        'vus_gaussian_best': best_vus,
        'best_gaussian_sigma': best_sigma,
        'learned_sigma_eff': sigma_eff,
        'learned_kernel': kernel.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='contamination_analysis/processed_u')
    parser.add_argument('--target_file', type=str, default='target_datasets.txt')
    parser.add_argument('--output_dir', type=str, default='baselines/results/score_aggregator_v2')
    parser.add_argument('--max_datasets', type=int, default=3)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--pt_epochs', type=int, default=20)
    parser.add_argument('--agg_epochs', type=int, default=50)
    parser.add_argument('--agg_lr', type=float, default=1e-2)
    parser.add_argument('--kernel_size', type=int, default=41)
    parser.add_argument('--init_width', type=float, default=3.0,
                        help='Initial Gaussian width for kernel')
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--model', type=str, default='PatchTST',
                        help='Model class name (for from-scratch mode)')
    parser.add_argument('--result_dir', type=str, default=None,
                        help='Reuse existing baseline results dir (e.g. baselines/results/PatchTST). '
                             'Skips model training, reads train_recon.csv + test_recon.csv.')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.target_file) as f:
        targets = [line.strip() for line in f if line.strip()]
    if args.max_datasets:
        targets = targets[:args.max_datasets]

    reuse_mode = args.result_dir is not None

    if reuse_mode:
        print(f"\n{'='*80}")
        print(f"Self-supervised Score Aggregator (REUSE mode)")
        print(f"  Result dir: {args.result_dir}")
        print(f"  Kernel: {args.kernel_size}, Init width: {args.init_width}")
        print(f"  Datasets: {len(targets)}")
        print(f"  Skip model training — reads train_recon.csv / test_recon.csv")
        print(f"{'='*80}\n")
    else:
        model_cls = get_model_class(args.model)
        model_kwargs = dict(
            d_model=32, n_heads=4, d_ff=64, dropout=0.1, factor=3,
            activation='gelu', e_layers=1, lr=1e-4, features='M', lradj='type1',
            early_stopping=args.early_stopping, patience=args.patience,
        )
        if args.model == 'PatchTST':
            model_kwargs.update(patch_len=8, stride=4)
        elif args.model == 'FreMLP':
            model_kwargs.update(sparsity_threshold=0.01)

        print(f"\n{'='*80}")
        print(f"Self-supervised Score Aggregator on {len(targets)} datasets")
        print(f"  Model: {args.model}")
        print(f"  Kernel: {args.kernel_size}, Init width: {args.init_width}")
        print(f"  Objective: minimize TV(score) — no Gaussian target")
        print(f"{'='*80}\n")

    all_results = []
    for ds in targets:
        print(f"\n{'='*60}")
        print(f"  {ds}")
        print(f"{'='*60}")
        try:
            if reuse_mode:
                result = run_on_dataset_reuse(ds, args.result_dir, args)
            else:
                result = run_on_dataset(ds, args.processed_dir, args, model_cls, model_kwargs)
            all_results.append(result)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    summary_df = pd.DataFrame(all_results)
    print(summary_df[['dataset', 'vus_raw', 'vus_agg', 'vus_gaussian_best', 'learned_sigma_eff']].to_string(
        index=False, float_format=lambda x: f'{x:.4f}'
    ))

    if len(all_results):
        print(f"\n  Mean VUS-PR:")
        print(f"    Raw MSE:            {summary_df['vus_raw'].mean():.4f}")
        print(f"    Self-sup agg:       {summary_df['vus_agg'].mean():.4f}")
        print(f"    Gaussian best:      {summary_df['vus_gaussian_best'].mean():.4f}")
        print(f"  Mean learned σ_eff:   {summary_df['learned_sigma_eff'].mean():.1f}")

    summary_df.to_csv(os.path.join(args.output_dir, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
