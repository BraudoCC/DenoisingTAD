"""Visualization for Method 1: iForest self-check."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, FIGSIZE_OVERVIEW, TOP_M_DIMS


def plot_iforest_overview(dataset_name, save_dir):
    """Plot training anomaly score curve with top-K segments highlighted."""
    scores_path = os.path.join(RESULTS_DIR, 'method1', dataset_name, 'anomaly_scores.npy')
    segments_path = os.path.join(RESULTS_DIR, 'method1', dataset_name, 'topk_segments.json')
    stats_path = os.path.join(PROCESSED_DIR, dataset_name, 'stats.json')
    train_path = os.path.join(PROCESSED_DIR, dataset_name, 'train.npy')

    if not os.path.exists(scores_path):
        print(f"No method1 results for {dataset_name}")
        return

    scores = np.load(scores_path)
    train_data = np.load(train_path)
    with open(stats_path) as f:
        stats = json.load(f)
    n_features = stats['n_features']

    with open(segments_path) as f:
        segments = json.load(f)

    # Select representative dimensions (highest variance)
    var_dims = np.argsort(np.var(train_data, axis=0))[-min(TOP_M_DIMS, n_features):][::-1]

    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(len(var_dims) + 1, 1, figsize=FIGSIZE_OVERVIEW, sharex=True)

    # Plot anomaly scores
    ax_score = axes[0]
    ax_score.plot(scores, color='steelblue', linewidth=0.5)
    ax_score.set_ylabel('Anomaly Score', fontsize=10)
    ax_score.set_title(f'{dataset_name} — iForest Anomaly Scores (Training Set)', fontsize=12)

    # Highlight top-K segments
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(segments)))
    for i, seg in enumerate(segments):
        for ax in axes:
            ax.axvspan(seg['start'], seg['end'], alpha=0.15, color=colors[i],
                       label=f"Top-{i + 1}" if ax == ax_score else None)
    if segments:
        ax_score.legend(fontsize=8, loc='upper right')

    # Plot top variable dimensions
    for i, dim in enumerate(var_dims):
        ax = axes[i + 1]
        ax.plot(train_data[:, dim], color='gray', linewidth=0.3)
        ax.set_ylabel(f'Dim {dim}', fontsize=9)

    ax.set_xlabel('Time Step', fontsize=10)

    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'm1_iforest_overview.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_method1_all(logger=None):
    """Generate Method 1 visualizations for all datasets."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    processed_datasets = sorted([
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
    ])

    for ds_name in processed_datasets:
        save_dir = os.path.join(FIGURES_DIR, ds_name)
        try:
            plot_iforest_overview(ds_name, save_dir)
        except Exception as e:
            if logger:
                logger.warning(f"Method1 viz failed for {ds_name}: {e}")

    print(f"Method1 visualizations generated for {len(processed_datasets)} datasets.")


if __name__ == '__main__':
    plot_method1_all()
