#!/usr/bin/env python3
"""Compare different loss functions for PatchTST-based anomaly detection.

Loss variants:
  - mse:      plain MSE reconstruction (baseline)
  - smooth:   MSE + λ * 1st-order smoothness of per-point error
  - smooth2:  MSE + λ * 2nd-order smoothness (curvature) of per-point error
  - tv:       MSE + λ * total-variation of per-point error (L1 on diff)
  - freq:     MSE + λ * high-frequency penalty (FFT weighted by freq^2)

Usage:
  python baselines/experiments/loss_comparison.py
  python baselines/experiments/loss_comparison.py --max_datasets 5
  python baselines/experiments/loss_comparison.py --loss_names mse,smooth --lams 0.01,0.1,1.0
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from baselines.runner import run_on_targets
from baselines.models.PatchTST import PatchTST


def main():
    parser = argparse.ArgumentParser(description='Loss function comparison')
    parser.add_argument('--processed_dir', type=str, default='contamination_analysis/processed_u')
    parser.add_argument('--target_file', type=str, default='target_datasets.txt')
    parser.add_argument('--output_dir', type=str, default='baselines/results/loss_comparison')
    parser.add_argument('--loss_names', type=str, default='mse,smooth,smooth2,tv,freq')
    parser.add_argument('--lams', type=str, default='0.1',
                        help='Comma-separated λ values to sweep')
    parser.add_argument('--max_datasets', type=int, default=None)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--e_layers', type=int, default=1)
    parser.add_argument('--patch_len', type=int, default=8)
    parser.add_argument('--patch_stride', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()

    loss_names = [s.strip() for s in args.loss_names.split(',')]
    lams = [float(x) for x in args.lams.split(',')]

    os.makedirs(args.output_dir, exist_ok=True)

    # Build experiment list
    experiments = []
    for ln in loss_names:
        if ln == 'mse':
            experiments.append({'loss_name': ln, 'loss_lam': 0.0})
        else:
            for lam in lams:
                experiments.append({'loss_name': ln, 'loss_lam': lam})

    print(f"{'='*80}")
    print(f"Loss function comparison: {len(experiments)} experiments × datasets")
    print(f"{'='*80}")
    for i, exp in enumerate(experiments):
        print(f"  [{i+1}] {exp['loss_name']:10s}  λ={exp['loss_lam']}")
    print()

    all_summaries = []

    for exp_cfg in experiments:
        loss_name = exp_cfg['loss_name']
        loss_lam = exp_cfg['loss_lam']

        run_tag = f"{loss_name}" if loss_name == 'mse' else f"{loss_name}_lam={loss_lam}"
        output_dir = os.path.join(args.output_dir, run_tag)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*80}")
        print(f"  {run_tag}")
        print(f"{'='*80}")

        model_kwargs = dict(
            d_model=args.d_model,
            n_heads=4,
            d_ff=64,
            dropout=0.1,
            factor=3,
            activation='gelu',
            e_layers=args.e_layers,
            patch_len=args.patch_len,
            stride=args.patch_stride,
            lr=args.lr,
            features='M',
            lradj='type1',
            early_stopping=args.early_stopping,
            patience=args.patience,
            loss_name=loss_name,
            loss_lam=loss_lam,
        )

        try:
            metrics_df = run_on_targets(
                model_cls=PatchTST,
                model_kwargs=model_kwargs,
                processed_dir=args.processed_dir,
                target_file=args.target_file,
                seq_len=args.seq_len,
                stride=1,
                batch_size=args.batch_size,
                test_batch_size=args.batch_size * 2,
                epochs=args.epochs,
                device=args.device,
                output_dir=output_dir,
                max_datasets=args.max_datasets,
            )

            valid = metrics_df.dropna(subset=['vus_pr'])
            mean_vus = valid['vus_pr'].mean() if len(valid) > 0 else float('nan')
            print(f"  {run_tag}: mean VUS-PR = {mean_vus:.4f}  ({len(valid)}/{len(metrics_df)} successful)")

            all_summaries.append({
                'loss_name': loss_name,
                'loss_lam': loss_lam,
                'tag': run_tag,
                'mean_vus_pr': mean_vus,
                'n_datasets': len(valid),
            })

        except Exception as e:
            print(f"  {run_tag}: FAILED — {e}")
            all_summaries.append({
                'loss_name': loss_name,
                'loss_lam': loss_lam,
                'tag': run_tag,
                'mean_vus_pr': float('nan'),
                'n_datasets': 0,
            })

    # ── Summary ──
    print(f"\n\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    summary_df = pd.DataFrame(all_summaries)
    print(summary_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    summary_df.to_csv(os.path.join(args.output_dir, 'loss_comparison_summary.csv'), index=False)
    print(f"\nSummary saved to {os.path.join(args.output_dir, 'loss_comparison_summary.csv')}")


if __name__ == '__main__':
    main()
