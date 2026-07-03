#!/usr/bin/env python3
"""Diagnose loss scale alignment: measure rec_loss vs smoothness term magnitudes.

Runs a few training steps and logs actual numeric values of each loss component.
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from baselines.dataloader import create_dataloaders
from baselines.bridge import iter_reconstruct_batches
from baselines.models.PatchTST import Model
from baselines.losses import (
    reconstruction_smooth_loss,
    reconstruction_second_order_smooth_loss,
    tv_smooth_loss,
    frequency_smooth_score_loss,
)


def measure_loss_scale(x, x_hat):
    """Measure raw magnitude of each loss component (no lambda)."""
    rec_loss = F.mse_loss(x_hat, x)

    if x.dim() == 3:
        score = torch.mean((x - x_hat) ** 2, dim=-1)  # [B, T]
    else:
        score = (x - x_hat) ** 2

    # First-order smoothness
    diff = score[:, 1:] - score[:, :-1]
    smooth1 = torch.mean(diff ** 2)

    # Second-order (curvature)
    curvature = score[:, 2:] - 2 * score[:, 1:-1] + score[:, :-2]
    smooth2 = torch.mean(curvature ** 2)

    # TV (L1 on diff)
    tv = torch.mean(torch.abs(diff))

    # Frequency
    S = torch.fft.rfft(score, dim=-1)
    power = torch.abs(S) ** 2
    F_len = power.shape[-1]
    freq = torch.arange(F_len, device=power.device).float()
    weight = freq ** 2
    weight = weight / (weight.max() + 1e-8)
    freq_term = torch.mean(power * weight)

    return {
        "rec_loss": float(rec_loss),
        "smooth1": float(smooth1),
        "smooth2": float(smooth2),
        "tv": float(tv),
        "freq": float(freq_term),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='contamination_analysis/processed_u')
    parser.add_argument('--dataset', type=str, default='001_NAB_id_1_Facility_tr_1007_1st_2014')
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}")
    print(f"Running {args.steps} training steps to measure loss scales...\n")

    # Create dataloader
    _, train_loader, _, _ = create_dataloaders(
        args.processed_dir, args.dataset,
        seq_len=args.seq_len, stride=1, pred_len=0,
        batch_size=args.batch_size, test_batch_size=args.batch_size,
        device=args.device
    )

    # Build model
    from types import SimpleNamespace
    configs = SimpleNamespace(
        seq_len=args.seq_len, pred_len=args.seq_len,
        input_c=1, c_out=1,
        d_model=32, n_heads=4, d_ff=64,
        dropout=0.1, factor=3, activation='gelu', e_layers=1,
    )
    model = Model(configs, patch_len=8, stride=4).float().to(args.device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Run a few steps and measure
    history = {k: [] for k in ["rec_loss", "smooth1", "smooth2", "tv", "freq"]}

    for step, (batch_x, _) in enumerate(iter_reconstruct_batches(train_loader)):
        if step >= args.steps:
            break

        batch_x = batch_x.float().to(args.device)
        optimizer.zero_grad()
        outputs = model(batch_x)

        scales = measure_loss_scale(batch_x, outputs)
        for k, v in scales.items():
            history[k].append(v)

        # Use MSE for training
        loss = F.mse_loss(outputs, batch_x)
        loss.backward()
        optimizer.step()

        if step == 0 or step == args.steps - 1:
            ratio1 = scales["smooth1"] / max(scales["rec_loss"], 1e-8)
            ratio2 = scales["smooth2"] / max(scales["rec_loss"], 1e-8)
            ratiotv = scales["tv"] / max(scales["rec_loss"], 1e-8)
            ratiofq = scales["freq"] / max(scales["rec_loss"], 1e-8)
            print(f"  Step {step:2d}: rec={scales['rec_loss']:.6f}  "
                  f"smooth1={scales['smooth1']:.8f} (ratio={ratio1:.1e})  "
                  f"smooth2={scales['smooth2']:.8f} (ratio={ratio2:.1e})  "
                  f"tv={scales['tv']:.6f} (ratio={ratiotv:.1e})  "
                  f"freq={scales['freq']:.8f} (ratio={ratiofq:.1e})")

    # Summary
    print(f"\n{'='*70}")
    print(f"Average over {args.steps} steps:")
    print(f"{'='*70}")
    avg = {k: np.mean(v) for k, v in history.items()}
    for k in ["rec_loss", "smooth1", "smooth2", "tv", "freq"]:
        print(f"  {k:12s}: {avg[k]:.8f}")

    print(f"\n  Rec vs regularizer ratios:")
    print(f"  smooth1 / rec = {avg['smooth1']/avg['rec_loss']:.2e}  → need λ ≈ {avg['rec_loss']/avg['smooth1']:.0f} for 1:1")
    print(f"  smooth2 / rec = {avg['smooth2']/avg['rec_loss']:.2e}  → need λ ≈ {avg['rec_loss']/avg['smooth2']:.0f} for 1:1")
    print(f"  tv / rec      = {avg['tv']/avg['rec_loss']:.2e}  → need λ ≈ {avg['rec_loss']/avg['tv']:.0f} for 1:1")
    print(f"  freq / rec    = {avg['freq']/avg['rec_loss']:.2e}  → need λ ≈ {avg['rec_loss']/avg['freq']:.0f} for 1:1")


if __name__ == '__main__':
    main()
