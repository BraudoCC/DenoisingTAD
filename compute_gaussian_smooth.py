#!/usr/bin/env python3
"""Compare VUS-PR before and after Gaussian smoothing on PatchTST anomaly scores."""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines.metrics import compute_vus_pr


def smooth_and_compare(result_dir, sigmas=(1, 2, 3, 5, 10)):
    datasets = sorted(
        d for d in os.listdir(result_dir)
        if os.path.isdir(os.path.join(result_dir, d))
    )

    rows = []
    for ds in datasets:
        scores_path = os.path.join(result_dir, ds, 'scores.csv')
        if not os.path.exists(scores_path):
            continue

        df = pd.read_csv(scores_path)
        y_true = df['y_true'].values
        score_raw = df['score'].values

        # Before smoothing
        vus_before = compute_vus_pr(y_true, score_raw)

        row = {'dataset': ds, 'vus_pr_before': vus_before}
        for s in sigmas:
            score_smooth = gaussian_filter1d(score_raw, sigma=s)
            vus_after = compute_vus_pr(y_true, score_smooth)
            row[f'vus_pr_sigma={s}'] = vus_after
        rows.append(row)

    results = pd.DataFrame(rows)

    print(f"\n{'='*80}")
    print(f"Gaussian 平滑前后 VUS-PR 对比 ({len(datasets)} datasets)")
    print(f"{'='*80}\n")

    # Per-dataset
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    # Summary
    print(f"\n{'='*80}")
    print("Summary (mean VUS-PR)")
    print(f"{'='*80}")
    valid = results.dropna()
    print(f"  Before smoothing:  {valid['vus_pr_before'].mean():.4f}")
    for s in sigmas:
        col = f'vus_pr_sigma={s}'
        valid_s = results.dropna(subset=[col])
        delta = (valid_s[col] - valid_s['vus_pr_before']).mean()
        print(f"  sigma={s:>2}:          {valid_s[col].mean():.4f}  (Δ={delta:+.4f})")

    # Best sigma per dataset
    print(f"\n{'='*80}")
    print("Each dataset's best sigma")
    print(f"{'='*80}")
    for _, row in results.iterrows():
        vals = {s: row[f'vus_pr_sigma={s}'] for s in sigmas if not np.isnan(row[f'vus_pr_sigma={s}'])}
        if not vals:
            continue
        best_s = max(vals, key=vals.get)
        before = row['vus_pr_before']
        after = vals[best_s]
        marker = " ↑" if after > before else " ↓"
        print(f"  {row['dataset']:<60} best σ={best_s}  {before:.4f} → {after:.4f}{marker}")

    # Win/Loss count
    print(f"\n{'='*80}")
    print("Win/Loss vs before (best sigma per dataset)")
    print(f"{'='*80}")
    wins = losses = ties = 0
    for _, row in results.iterrows():
        after_vals = [row[f'vus_pr_sigma={s}'] for s in sigmas]
        best = max(after_vals)
        if best > row['vus_pr_before'] + 1e-6:
            wins += 1
        elif best < row['vus_pr_before'] - 1e-6:
            losses += 1
        else:
            ties += 1
    print(f"  Improved: {wins}  |  Worsened: {losses}  |  Unchanged: {ties}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', type=str, default='baselines/results/PatchTST')
    parser.add_argument('--sigmas', type=str, default='1,2,3,5,10',
                        help='Comma-separated sigma values for Gaussian smoothing')
    args = parser.parse_args()

    sigmas = [float(x) for x in args.sigmas.split(',')]
    smooth_and_compare(args.result_dir, sigmas)
