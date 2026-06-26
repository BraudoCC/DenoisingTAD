"""1D visualization for univariate TSB-AD-U experiment."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import PROCESSED_DIR_U, RESULTS_DIR_U, FIGURES_DIR_U, MATCH_TOP_K


def plot_iforest(dataset_name, save_dir):
    scores_path = os.path.join(RESULTS_DIR_U, 'method1', dataset_name, 'anomaly_scores.npy')
    segments_path = os.path.join(RESULTS_DIR_U, 'method1', dataset_name, 'topk_segments.json')
    train_path = os.path.join(PROCESSED_DIR_U, dataset_name, 'train.npy')

    if not os.path.exists(scores_path):
        return

    scores = np.load(scores_path)
    train_data = np.load(train_path)

    with open(segments_path) as f:
        segments = json.load(f)

    os.makedirs(save_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 8), sharex=True,
                                    gridspec_kw={'height_ratios': [1, 3]})

    # Anomaly score
    valid_mask = ~np.isnan(scores)
    ax1.plot(np.where(valid_mask)[0], scores[valid_mask], color='steelblue', linewidth=0.5)
    ax1.set_ylabel('Anomaly Score', fontsize=10)
    ax1.set_title(f'{dataset_name} — iForest Self-check', fontsize=12)

    colors = plt.cm.Reds(np.linspace(0.3, 0.9, max(len(segments), 1)))
    for i, seg in enumerate(segments):
        for ax in (ax1, ax2):
            ax.axvspan(seg['start'], seg['end'], alpha=0.12, color=colors[i])

    # Training data
    ax2.plot(train_data, color='gray', linewidth=0.4)
    ax2.set_ylabel('Value', fontsize=10)
    ax2.set_xlabel('Time Step', fontsize=10)

    # Zoom in on top segment
    if segments:
        top_seg = segments[0]
        pad = max(50, (top_seg['end'] - top_seg['start']) * 2)
        zs = max(0, top_seg['start'] - pad)
        ze = min(len(train_data), top_seg['end'] + pad)
        ax2.set_xlim(zs, ze)

    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'm1_iforest.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_segment_match(dataset_name, save_dir):
    seg_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'segment_matches.json')
    if not os.path.exists(seg_path):
        return
    with open(seg_path) as f:
        seg_matches = json.load(f)
    if not seg_matches:
        return

    test_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'test.npy'))
    train_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'train.npy'))

    os.makedirs(save_dir, exist_ok=True)

    for idx, seg in enumerate(seg_matches[:5]):
        if not seg['top_matches']:
            continue
        n_cols = 1 + min(MATCH_TOP_K, len(seg['top_matches']))
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4), squeeze=False)

        q = test_data[seg['test_start']:seg['test_end'] + 1]
        axes[0, 0].plot(q, color='darkred', linewidth=0.8)
        axes[0, 0].set_title(f"Test Anomaly [{seg['test_start']}:{seg['test_end']}]", fontsize=10)

        for j, m in enumerate(seg['top_matches'][:MATCH_TOP_K]):
            w = train_data[m['start']:m['end']]
            axes[0, j + 1].plot(w, color='steelblue', linewidth=0.8)
            axes[0, j + 1].set_title(f"Train [{m['start']}:{m['end']}]\nDTW={m['dtw_dist']:.3f} r={m['pearson_corr']:.3f}", fontsize=9)

        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, f'm2a_seg_{idx}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)


def plot_point_match(dataset_name, save_dir):
    pt_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'point_matches.json')
    if not os.path.exists(pt_path):
        return
    with open(pt_path) as f:
        pt_matches = json.load(f)
    if not pt_matches:
        return

    test_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'test.npy'))
    train_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'train.npy'))

    os.makedirs(save_dir, exist_ok=True)
    ctx_w = 40

    for idx, pt in enumerate(pt_matches[:5]):
        if not pt['top_matches']:
            continue
        n_cols = 1 + min(MATCH_TOP_K, len(pt['top_matches']))
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4), squeeze=False)

        tp = pt['test_position']
        ts, te = max(0, tp - ctx_w), min(len(test_data), tp + ctx_w + 1)
        axes[0, 0].plot(range(ts, te), test_data[ts:te], color='gray', linewidth=0.6)
        axes[0, 0].axvline(tp, color='darkred', linewidth=2, linestyle='--')
        axes[0, 0].set_title(f"Test Point t={tp}\nspike={pt['test_spike_score']:.3f}", fontsize=10)

        for j, m in enumerate(pt['top_matches'][:MATCH_TOP_K]):
            mp = m['train_position']
            ms, me = max(0, mp - ctx_w), min(len(train_data), mp + ctx_w + 1)
            axes[0, j + 1].plot(range(ms, me), train_data[ms:me], color='steelblue', linewidth=0.6)
            axes[0, j + 1].axvline(mp, color='darkred', linewidth=2, linestyle='--')
            axes[0, j + 1].set_title(f"Train t={mp}\nscore={m['match_score']:.3f}", fontsize=10)

        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, f'm2b_pt_{idx}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)


# ---- Context-aware multi-granularity combined view ----

CONTEXT_RATIOS = [0.5, 2.0, 5.0]
CONTEXT_FILE_TAGS = ['fine', 'medium', 'coarse']
CONTEXT_LABELS = ['Fine (0.5x)', 'Medium (2x)', 'Coarse (5x)']


def _plot_context_row(ax, data, center_start, center_end, context_ratio, color_center, label):
    """Plot one row: center region highlighted, with surrounding context."""
    seg_len = center_end - center_start
    ctx = int(seg_len * context_ratio)

    view_start = max(0, center_start - ctx)
    view_end = min(len(data), center_end + ctx)

    x = np.arange(view_start, view_end)
    y = data[view_start:view_end]

    ax.plot(x, y, color='gray', linewidth=0.5)
    ax.axvspan(center_start, center_end, alpha=0.25, color=color_center)
    ax.set_ylabel(label, fontsize=9)


def plot_context_combined(dataset_name, save_dir):
    """For each test anomaly, create 3 figures (Fine/Medium/Coarse).
    Each figure: 4 rows: test anomaly (top) + top-3 train matches.
    Similarity matching uses the same DTW+Pearson method as m2a.
    """
    seg_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'segment_matches.json')
    if not os.path.exists(seg_path):
        return
    with open(seg_path) as f:
        seg_matches = json.load(f)
    if not seg_matches:
        return

    test_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'test.npy'))
    train_data = np.load(os.path.join(PROCESSED_DIR_U, dataset_name, 'train.npy'))
    os.makedirs(save_dir, exist_ok=True)

    # Up to 5 test anomaly segments
    for idx, seg in enumerate(seg_matches[:5]):
        if not seg['top_matches']:
            continue

        seg_start = seg['test_start']
        seg_end = seg['test_end']
        n_top = min(3, len(seg['top_matches']))

        # For each granularity level, create one figure
        for ratio, tag in zip(CONTEXT_RATIOS, CONTEXT_FILE_TAGS):
            n_rows = 1 + n_top
            fig, axes = plt.subplots(n_rows, 1, figsize=(22, 3.5 * n_rows), sharex=False)

            # Row 0: test anomaly
            _plot_context_row(axes[0], test_data, seg_start, seg_end,
                              ratio, 'darkred', f'Test [{seg_start}:{seg_end}]')
            axes[0].set_title(f'{dataset_name} — {tag} context | Test anomaly #{idx} '
                              f'len={seg_end - seg_start}', fontsize=11, fontweight='bold')

            # Rows 1-3: training top matches
            for j in range(n_top):
                m = seg['top_matches'][j]
                _plot_context_row(axes[1 + j], train_data, m['start'], m['end'],
                                  ratio, 'steelblue',
                                  f'Train #{j+1} [{m["start"]}:{m["end"]}] '
                                  f'DTW={m["dtw_dist"]:.3f} r={m["pearson_corr"]:.3f}')

            axes[-1].set_xlabel('Time Step', fontsize=10)
            plt.tight_layout()
            fig.savefig(os.path.join(save_dir, f'ctx_{tag}_{idx}.png'),
                        dpi=150, bbox_inches='tight')
            plt.close(fig)


def plot_all(logger=None):
    os.makedirs(FIGURES_DIR_U, exist_ok=True)
    datasets = sorted([d for d in os.listdir(PROCESSED_DIR_U)
                       if os.path.isdir(os.path.join(PROCESSED_DIR_U, d))])

    for ds in datasets:
        sd = os.path.join(FIGURES_DIR_U, ds)
        try:
            plot_iforest(ds, sd)
            plot_segment_match(ds, sd)
            plot_point_match(ds, sd)
            plot_context_combined(ds, sd)
        except Exception as e:
            if logger:
                logger.warning(f"Viz failed {ds}: {e}")

    print(f"Visualizations generated for {len(datasets)} datasets.")


if __name__ == '__main__':
    plot_all()
