"""Aggregate univariate experiment results into summary CSV."""

import os
import json
import csv
import numpy as np
import logging

from config import PROCESSED_DIR_U, RESULTS_DIR_U


def get_logger():
    logger = logging.getLogger('u_aggregate')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def aggregate_dataset(dataset_name):
    row = {'dataset': dataset_name}
    stats_path = os.path.join(PROCESSED_DIR_U, dataset_name, 'stats.json')
    m1_path = os.path.join(RESULTS_DIR_U, 'method1', dataset_name, 'topk_segments.json')
    m2c_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'anomaly_classes.json')
    m2s_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'segment_matches.json')
    m2p_path = os.path.join(RESULTS_DIR_U, 'method2', dataset_name, 'point_matches.json')

    if os.path.exists(stats_path):
        with open(stats_path) as f:
            s = json.load(f)
        row.update({k: s.get(k, 0) for k in ['train_len', 'test_len', 'train_anomalies',
                                               'train_anomaly_ratio', 'test_anomaly_count',
                                               'test_anomaly_ratio', 'segment_len_mean',
                                               'train_has_anomalies']})

    if os.path.exists(m1_path):
        with open(m1_path) as f:
            segs = json.load(f)
        sc = [x['score'] for x in segs]
        row['m1_topk_count'] = len(segs)
        row['m1_topk_mean'] = round(np.mean(sc), 6) if sc else 0.0
        row['m1_topk_max'] = round(np.max(sc), 6) if sc else 0.0
    else:
        row['m1_topk_count'] = row['m1_topk_mean'] = row['m1_topk_max'] = 0

    if os.path.exists(m2c_path):
        with open(m2c_path) as f:
            c = json.load(f)
        row['m2_segment_count'] = c['stats']['segment_count']
        row['m2_point_count'] = c['stats']['point_count']
    else:
        row['m2_segment_count'] = row['m2_point_count'] = 0

    if os.path.exists(m2s_path):
        with open(m2s_path) as f:
            sm = json.load(f)
        top1 = [x['top_matches'][0]['combined_score'] for x in sm if x['top_matches']]
        row['m2a_top1_mean'] = round(np.mean(top1), 6) if top1 else 0.0
        row['m2a_top1_max'] = round(np.max(top1), 6) if top1 else 0.0
    else:
        row['m2a_top1_mean'] = row['m2a_top1_max'] = 0.0

    if os.path.exists(m2p_path):
        with open(m2p_path) as f:
            pm = json.load(f)
        top1 = [x['top_matches'][0]['match_score'] for x in pm if x['top_matches']]
        row['m2b_top1_mean'] = round(np.mean(top1), 6) if top1 else 0.0
        row['m2b_top1_max'] = round(np.max(top1), 6) if top1 else 0.0
    else:
        row['m2b_top1_mean'] = row['m2b_top1_max'] = 0.0

    row['overall_judgment'] = 'pending'
    return row


def run_aggregation(logger=None):
    if logger is None:
        logger = get_logger()

    summary_dir = os.path.join(RESULTS_DIR_U, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    datasets = sorted([d for d in os.listdir(PROCESSED_DIR_U)
                       if os.path.isdir(os.path.join(PROCESSED_DIR_U, d))])

    rows = []
    for ds in datasets:
        try:
            rows.append(aggregate_dataset(ds))
        except Exception as e:
            logger.error(f"Aggregate failed {ds}: {e}")

    fields = ['dataset', 'train_len', 'test_len', 'train_anomalies', 'train_anomaly_ratio',
              'test_anomaly_count', 'test_anomaly_ratio', 'train_has_anomalies',
              'segment_len_mean', 'm1_topk_count', 'm1_topk_mean', 'm1_topk_max',
              'm2_segment_count', 'm2_point_count', 'm2a_top1_mean', 'm2a_top1_max',
              'm2b_top1_mean', 'm2b_top1_max', 'overall_judgment']

    csv_path = os.path.join(summary_dir, 'contamination_report.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    logger.info(f"Report: {csv_path} ({len(rows)} rows)")

    # Quick stats
    train_anom = sum(1 for r in rows if r['train_has_anomalies'])
    logger.info(f"Train contaminated: {train_anom}/{len(rows)}")

    return rows


if __name__ == '__main__':
    run_aggregation()
