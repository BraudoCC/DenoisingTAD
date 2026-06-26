"""Visualization for Method 2: cross-sequence similarity matching."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, TOP_M_DIMS, MATCH_TOP_K


def plot_segment_match(dataset_name, save_dir):
    """Plot test segment anomalies vs training top-K matches."""
    seg_path = os.path.join(RESULTS_DIR, 'method2', dataset_name, 'segment_matches.json')
    if not os.path.exists(seg_path):
        return

    with open(seg_path) as f:
        segment_matches = json.load(f)

    if not segment_matches:
        return

    test_path = os.path.join(PROCESSED_DIR, dataset_name, 'test.npy')
    train_path = os.path.join(PROCESSED_DIR, dataset_name, 'train.npy')
    test_data = np.load(test_path)
    train_data = np.load(train_path)
    n_features = test_data.shape[1]
    show_dims = min(TOP_M_DIMS, n_features)

    os.makedirs(save_dir, exist_ok=True)

    # Plot up to 5 segment anomalies
    for idx, seg in enumerate(segment_matches[:5]):
        if not seg['top_matches']:
            continue

        n_cols = 1 + len(seg['top_matches'])  # test + training matches
        fig, axes = plt.subplots(show_dims, n_cols,
                                  figsize=(4 * n_cols, 3 * show_dims),
                                  squeeze=False)

        # Set column titles
        axes[0, 0].set_title(f"Test Anomaly\n[{seg['test_start']}:{seg['test_end']}]",
                             fontsize=11, fontweight='bold')
        for j, m in enumerate(seg['top_matches']):
            axes[0, j + 1].set_title(
                f"Train Match {j + 1}\n[{m['start']}:{m['end']}]\n"
                f"DTW={m['dtw_dist']:.3f} r={m['pearson_corr']:.3f}",
                fontsize=9)

        # Use first few dimensions
        query = test_data[seg['test_start']:seg['test_end'] + 1]
        for d in range(show_dims):
            # Test anomaly
            axes[d, 0].plot(query[:, d], color='darkred', linewidth=1)
            axes[d, 0].set_ylabel(f'Dim {d}', fontsize=9)

            # Training matches
            for j, m in enumerate(seg['top_matches']):
                window = train_data[m['start']:m['end']]
                axes[d, j + 1].plot(window[:, d], color='steelblue', linewidth=1)

        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, f'm2a_segment_match_{idx}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)


def plot_point_match(dataset_name, save_dir):
    """Plot test point anomalies vs training top-K matches."""
    pt_path = os.path.join(RESULTS_DIR, 'method2', dataset_name, 'point_matches.json')
    if not os.path.exists(pt_path):
        return

    with open(pt_path) as f:
        point_matches = json.load(f)

    if not point_matches:
        return

    test_path = os.path.join(PROCESSED_DIR, dataset_name, 'test.npy')
    train_path = os.path.join(PROCESSED_DIR, dataset_name, 'train.npy')
    test_data = np.load(test_path)
    train_data = np.load(train_path)
    n_features = test_data.shape[1]

    os.makedirs(save_dir, exist_ok=True)

    ctx_w = 30  # context window for plotting

    # Plot up to 5 point anomalies
    for idx, pt in enumerate(point_matches[:5]):
        if not pt['top_matches'] or not pt['signature_dims']:
            continue

        sig_dims = pt['signature_dims'][:min(TOP_M_DIMS, len(pt['signature_dims']))]
        n_dims = len(sig_dims)

        n_cols = 1 + min(MATCH_TOP_K, len(pt['top_matches']))
        fig, axes = plt.subplots(n_dims, n_cols,
                                  figsize=(4 * n_cols, 3 * n_dims),
                                  squeeze=False)

        axes[0, 0].set_title(f"Test Point Anomaly\npos={pt['test_position']}",
                             fontsize=11, fontweight='bold')

        # Test context
        t_pos = pt['test_position']
        t_start = max(0, t_pos - ctx_w)
        t_end = min(len(test_data), t_pos + ctx_w + 1)

        for d_idx, dim in enumerate(sig_dims):
            axes[d_idx, 0].plot(range(t_start, t_end), test_data[t_start:t_end, dim],
                                color='gray', linewidth=0.8)
            axes[d_idx, 0].axvline(t_pos, color='darkred', linewidth=2, linestyle='--')
            axes[d_idx, 0].set_ylabel(f'Dim {dim}', fontsize=9)

        # Training matches
        for j, m in enumerate(pt['top_matches'][:MATCH_TOP_K]):
            m_pos = m['train_position']
            m_start = max(0, m_pos - ctx_w)
            m_end = min(len(train_data), m_pos + ctx_w + 1)

            axes[0, j + 1].set_title(
                f"Train Match {j + 1}\npos={m_pos} score={m['match_score']:.3f}",
                fontsize=9)

            for d_idx, dim in enumerate(sig_dims):
                axes[d_idx, j + 1].plot(range(m_start, m_end),
                                         train_data[m_start:m_end, dim],
                                         color='steelblue', linewidth=0.8)
                axes[d_idx, j + 1].axvline(m_pos, color='darkred', linewidth=2, linestyle='--')

        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, f'm2b_point_match_{idx}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)


def plot_method2_all(logger=None):
    """Generate Method 2 visualizations for all datasets."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    processed_datasets = sorted([
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
    ])

    for ds_name in processed_datasets:
        save_dir = os.path.join(FIGURES_DIR, ds_name)
        try:
            plot_segment_match(ds_name, save_dir)
            plot_point_match(ds_name, save_dir)
        except Exception as e:
            if logger:
                logger.warning(f"Method2 viz failed for {ds_name}: {e}")

    print(f"Method2 visualizations generated.")


if __name__ == '__main__':
    plot_method2_all()
