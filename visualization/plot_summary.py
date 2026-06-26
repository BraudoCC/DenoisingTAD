"""Summary visualizations: heatmap and domain statistics."""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR


def plot_contamination_heatmap(csv_path, save_path):
    """Plot a heatmap of key metrics across all datasets."""
    if not os.path.exists(csv_path):
        print(f"Report not found: {csv_path}")
        return

    rows = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return

    # Select metrics for heatmap
    metrics = [
        'test_anomaly_ratio', 'train_has_anomalies',
        'm1_topk_mean_score', 'm1_topk_max_score',
        'm2a_top1_similarity_mean', 'm2a_top1_similarity_max',
        'm2b_top1_spike_mean', 'm2b_top1_spike_max',
    ]
    metric_labels = [
        'Test Anom Ratio', 'Train Has Anom',
        'M1 TopK Mean', 'M1 TopK Max',
        'M2A Sim Mean', 'M2A Sim Max',
        'M2B Spike Mean', 'M2B Spike Max',
    ]

    dataset_labels = [r['family'] for r in rows]

    data = np.zeros((len(rows), len(metrics)))
    for i, row in enumerate(rows):
        for j, m in enumerate(metrics):
            val = row.get(m, 0)
            if isinstance(val, str) and val.lower() in ('true', 'false'):
                val = 1.0 if val.lower() == 'true' else 0.0
            data[i, j] = float(val)

    # Normalize each column to [0,1] for colormap
    data_norm = np.zeros_like(data)
    for j in range(len(metrics)):
        col = data[:, j]
        col_min, col_max = col.min(), col.max()
        if col_max - col_min > 1e-10:
            data_norm[:, j] = (col - col_min) / (col_max - col_min)
        else:
            data_norm[:, j] = 0.5

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, max(6, len(rows) * 0.4)))
    im = ax.imshow(data_norm, aspect='auto', cmap='YlOrRd')

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(dataset_labels, fontsize=9)
    ax.set_title('Training Data Contamination Assessment — Summary Heatmap', fontsize=13)

    # Annotate cells with raw values
    for i in range(len(rows)):
        for j in range(len(metrics)):
            val = data[i, j]
            if abs(val) < 0.001:
                text = '0'
            elif abs(val) < 1:
                text = f'{val:.3f}'
            elif abs(val) < 10:
                text = f'{val:.2f}'
            else:
                text = f'{val:.1f}'
            ax.text(j, i, text, ha='center', va='center', fontsize=7,
                    color='white' if data_norm[i, j] > 0.6 else 'black')

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_domain_summary(stats_path, save_path):
    """Plot bar chart of contamination by domain."""
    if not os.path.exists(stats_path):
        return

    with open(stats_path) as f:
        global_stats = json.load(f)

    domain_dist = global_stats.get('domain_distribution', {})
    if not domain_dist:
        return

    domains = list(domain_dist.keys())
    counts = [domain_dist[d]['count'] for d in domains]
    anomaly_counts = [domain_dist[d].get('train_anomalies', 0) for d in domains]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(domains))
    width = 0.35

    bars1 = ax.bar(x - width / 2, counts, width, label='Total Datasets', color='steelblue')
    bars2 = ax.bar(x + width / 2, anomaly_counts, width,
                    label='Train Has Anomalies', color='indianred')

    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Dataset Contamination by Domain', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=10)
    ax.legend(fontsize=10)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha='center', fontsize=9)
    for bar in bars2:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(int(bar.get_height())), ha='center', fontsize=9, color='indianred')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_summary_all(logger=None):
    """Generate all summary visualizations."""
    summary_dir = os.path.join(FIGURES_DIR, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, 'summary', 'contamination_report.csv')
    stats_path = os.path.join(RESULTS_DIR, 'summary', 'global_stats.json')

    plot_contamination_heatmap(csv_path, os.path.join(summary_dir, 'contamination_heatmap.png'))
    plot_domain_summary(stats_path, os.path.join(summary_dir, 'domain_summary.png'))

    print("Summary visualizations generated.")


if __name__ == '__main__':
    plot_summary_all()
