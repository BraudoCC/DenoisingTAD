"""Aggregate results from Method 1 and Method 2 into summary reports."""

import os
import json
import csv
import numpy as np
import logging

from config import PROCESSED_DIR, RESULTS_DIR


def get_logger():
    logger = logging.getLogger('aggregate')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def extract_family_name(dataset_name):
    """Extract family name from dataset filename."""
    parts = dataset_name.split('_')
    if len(parts) >= 2:
        return parts[1]
    return dataset_name


def extract_domain(dataset_name):
    """Extract domain from dataset filename."""
    for domain in ['Sensor', 'HumanActivity', 'Medical', 'Facility', 'Environment', 'Finance']:
        if domain in dataset_name:
            return domain
    return 'Unknown'


def aggregate_dataset(dataset_name):
    """Aggregate results for a single dataset."""
    stats_path = os.path.join(PROCESSED_DIR, dataset_name, 'stats.json')
    m1_path = os.path.join(RESULTS_DIR, 'method1', dataset_name, 'topk_segments.json')
    m1_scores_path = os.path.join(RESULTS_DIR, 'method1', dataset_name, 'anomaly_scores.npy')
    m2_classes_path = os.path.join(RESULTS_DIR, 'method2', dataset_name, 'anomaly_classes.json')
    m2_seg_path = os.path.join(RESULTS_DIR, 'method2', dataset_name, 'segment_matches.json')
    m2_pt_path = os.path.join(RESULTS_DIR, 'method2', dataset_name, 'point_matches.json')

    row = {
        'dataset': dataset_name,
        'family': extract_family_name(dataset_name),
        'domain': extract_domain(dataset_name),
    }

    # From stats.json
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        row['n_features'] = stats.get('n_features', 0)
        row['train_len'] = stats.get('train_len', 0)
        row['test_len'] = stats.get('test_len', 0)
        row['test_anomaly_count'] = stats.get('test_anomaly_count', 0)
        row['test_anomaly_ratio'] = stats.get('test_anomaly_ratio', 0)
        row['train_has_anomalies'] = stats.get('train_has_anomalies', False)
    else:
        row['n_features'] = 0
        row['train_len'] = 0
        row['test_len'] = 0
        row['test_anomaly_count'] = 0
        row['test_anomaly_ratio'] = 0
        row['train_has_anomalies'] = False

    # Method 1
    if os.path.exists(m1_path):
        with open(m1_path) as f:
            m1_segments = json.load(f)
        scores = [s['score'] for s in m1_segments] if m1_segments else []
        row['m1_topk_count'] = len(m1_segments)
        row['m1_topk_mean_score'] = round(float(np.mean(scores)), 6) if scores else 0.0
        row['m1_topk_max_score'] = round(float(np.max(scores)), 6) if scores else 0.0
    else:
        row['m1_topk_count'] = 0
        row['m1_topk_mean_score'] = 0.0
        row['m1_topk_max_score'] = 0.0

    # Method 2 classification
    if os.path.exists(m2_classes_path):
        with open(m2_classes_path) as f:
            m2_classes = json.load(f)
        cs = m2_classes.get('classification_stats', {})
        row['m2a_segment_count'] = cs.get('segment_count', 0)
        row['m2b_point_count'] = cs.get('point_count', 0)
        row['m2_total_anomaly_points'] = cs.get('total_anomaly_points', 0)
    else:
        row['m2a_segment_count'] = 0
        row['m2b_point_count'] = 0
        row['m2_total_anomaly_points'] = 0

    # Method 2A: segment match quality
    if os.path.exists(m2_seg_path):
        with open(m2_seg_path) as f:
            m2_seg = json.load(f)
        top1_sims = []
        for seg in m2_seg:
            if seg['top_matches']:
                top1_sims.append(seg['top_matches'][0]['combined_score'])
        row['m2a_top1_similarity_mean'] = round(float(np.mean(top1_sims)), 6) if top1_sims else 0.0
        row['m2a_top1_similarity_max'] = round(float(np.max(top1_sims)), 6) if top1_sims else 0.0
    else:
        row['m2a_top1_similarity_mean'] = 0.0
        row['m2a_top1_similarity_max'] = 0.0

    # Method 2B: point match quality
    if os.path.exists(m2_pt_path):
        with open(m2_pt_path) as f:
            m2_pt = json.load(f)
        top1_scores = []
        for pt in m2_pt:
            if pt['top_matches']:
                top1_scores.append(pt['top_matches'][0]['match_score'])
        row['m2b_top1_spike_mean'] = round(float(np.mean(top1_scores)), 6) if top1_scores else 0.0
        row['m2b_top1_spike_max'] = round(float(np.max(top1_scores)), 6) if top1_scores else 0.0
    else:
        row['m2b_top1_spike_mean'] = 0.0
        row['m2b_top1_spike_max'] = 0.0

    # Overall judgment (placeholder for manual review)
    row['overall_judgment'] = 'pending'

    return row


def compute_global_stats(rows):
    """Compute cross-dataset summary statistics."""
    n_total = len(rows)
    n_train_anomalies = sum(1 for r in rows if r['train_has_anomalies'])
    n_test_anomalies = sum(1 for r in rows if r['test_anomaly_count'] > 0)

    # By domain
    domain_stats = {}
    for r in rows:
        dom = r['domain']
        if dom not in domain_stats:
            domain_stats[dom] = {'count': 0, 'train_anomalies': 0}
        domain_stats[dom]['count'] += 1
        if r['train_has_anomalies']:
            domain_stats[dom]['train_anomalies'] += 1

    # Top datasets by m1 score and m2 similarity
    top_m1 = sorted(rows, key=lambda r: r['m1_topk_max_score'], reverse=True)[:5]
    top_m2a = sorted(rows, key=lambda r: r['m2a_top1_similarity_max'], reverse=True)[:5]
    top_m2b = sorted(rows, key=lambda r: r['m2b_top1_spike_max'], reverse=True)[:5]

    return {
        'n_datasets': n_total,
        'n_with_train_anomalies': n_train_anomalies,
        'n_with_test_anomalies': n_test_anomalies,
        'domain_distribution': domain_stats,
        'top_m1_scores': [{'dataset': r['dataset'], 'score': r['m1_topk_max_score']}
                          for r in top_m1],
        'top_m2a_similarity': [{'dataset': r['dataset'], 'score': r['m2a_top1_similarity_max']}
                               for r in top_m2a],
        'top_m2b_spike': [{'dataset': r['dataset'], 'score': r['m2b_top1_spike_max']}
                          for r in top_m2b],
    }


def run_aggregation(logger=None):
    """Aggregate all results into summary reports."""
    if logger is None:
        logger = get_logger()

    summary_dir = os.path.join(RESULTS_DIR, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    # Collect all processed datasets
    processed_datasets = sorted([
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
    ])

    logger.info(f"Aggregating results for {len(processed_datasets)} datasets")

    rows = []
    for ds_name in processed_datasets:
        try:
            row = aggregate_dataset(ds_name)
            rows.append(row)
        except Exception as e:
            logger.error(f"Aggregation failed for {ds_name}: {e}")

    # Write CSV
    if rows:
        fieldnames = [
            'dataset', 'family', 'domain', 'n_features', 'train_len', 'test_len',
            'test_anomaly_count', 'test_anomaly_ratio', 'train_has_anomalies',
            'm1_topk_count', 'm1_topk_mean_score', 'm1_topk_max_score',
            'm2a_segment_count', 'm2a_top1_similarity_mean', 'm2a_top1_similarity_max',
            'm2b_point_count', 'm2b_top1_spike_mean', 'm2b_top1_spike_max',
            'm2_total_anomaly_points', 'overall_judgment',
        ]
        csv_path = os.path.join(summary_dir, 'contamination_report.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Contamination report written to {csv_path}")

    # Write global stats
    global_stats = compute_global_stats(rows)
    stats_path = os.path.join(summary_dir, 'global_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(global_stats, f, indent=2)
    logger.info(f"Global stats written to {stats_path}")

    return rows, global_stats


if __name__ == '__main__':
    run_aggregation()
