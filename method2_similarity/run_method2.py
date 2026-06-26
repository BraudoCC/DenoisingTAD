"""Method 2 runner: cross-sequence similarity matching."""

import os
import json
import numpy as np
import logging

from config import PROCESSED_DIR, RESULTS_DIR
from method2_similarity.anomaly_classifier import classify_anomalies
from method2_similarity.segment_matcher import run_segment_matching
from method2_similarity.point_matcher import run_point_matching


def get_logger():
    logger = logging.getLogger('method2')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def run_method2(dataset_name, logger=None):
    """Run full method2 pipeline on a single dataset."""
    if logger is None:
        logger = get_logger()

    data_dir = os.path.join(PROCESSED_DIR, dataset_name)

    test_labels = np.load(os.path.join(data_dir, 'test_labels.npy'))
    test_data = np.load(os.path.join(data_dir, 'test.npy'))
    train_data = np.load(os.path.join(data_dir, 'train.npy'))
    train_std = np.load(os.path.join(data_dir, 'train_std.npy'))

    # Step 1: Classify anomalies
    segment_anomalies, point_anomalies, classification_stats = classify_anomalies(test_labels)

    logger.info(f"Method2 {dataset_name}: {classification_stats['segment_count']} segments, "
                f"{classification_stats['point_count']} points")

    # Step 2A: Segment anomaly matching
    segment_matches = []
    if len(segment_anomalies) > 0:
        segment_matches = run_segment_matching(segment_anomalies, test_data, train_data)
        logger.info(f"  Segment matching: {len(segment_matches)} anomalies matched")
    else:
        logger.info("  No segment anomalies, skipping 2A")

    # Step 2B: Point anomaly matching
    point_matches = []
    if len(point_anomalies) > 0:
        point_matches = run_point_matching(point_anomalies, test_data, train_data, train_std)
        logger.info(f"  Point matching: {len(point_matches)} anomalies matched")
    else:
        logger.info("  No point anomalies, skipping 2B")

    # Save results
    out_dir = os.path.join(RESULTS_DIR, 'method2', dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, 'anomaly_classes.json'), 'w') as f:
        json.dump({
            'segment_anomalies': segment_anomalies,
            'point_anomalies': point_anomalies,
            'classification_stats': classification_stats,
        }, f, indent=2, default=int)

    with open(os.path.join(out_dir, 'segment_matches.json'), 'w') as f:
        json.dump(segment_matches, f, indent=2)

    with open(os.path.join(out_dir, 'point_matches.json'), 'w') as f:
        json.dump(point_matches, f, indent=2)

    return {
        'classification_stats': classification_stats,
        'segment_matches': segment_matches,
        'point_matches': point_matches,
    }


def run_all_method2(logger=None):
    """Run method2 on all processed datasets."""
    if logger is None:
        logger = get_logger()

    os.makedirs(os.path.join(RESULTS_DIR, 'method2'), exist_ok=True)

    processed_datasets = sorted([
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
    ])

    logger.info(f"Running Method2 on {len(processed_datasets)} datasets")

    results = {}
    for ds_name in processed_datasets:
        try:
            result = run_method2(ds_name, logger)
            results[ds_name] = result
        except Exception as e:
            logger.error(f"Method2 failed for {ds_name}: {e}")

    logger.info(f"Method2 complete: {len(results)} datasets processed.")
    return results


if __name__ == '__main__':
    run_all_method2()
