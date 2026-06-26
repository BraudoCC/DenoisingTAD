import os
import sys
import json
import numpy as np
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, PROCESSED_DIR, DATASET_FILES
from data_processing.data_loader import load_and_split_data


def get_logger():
    logger = logging.getLogger('preprocess')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def compute_stats(train_data, train_labels, test_data, test_labels):
    """Compute basic statistics for a dataset."""
    n_features = train_data.shape[1]

    # Z-score normalization based on training mean/std
    train_mean = np.mean(train_data, axis=0)
    train_std = np.std(train_data, axis=0)
    train_std[train_std == 0] = 1.0  # avoid division by zero for constant dims

    # Normalize
    train_norm = (train_data - train_mean) / train_std
    test_norm = (test_data - train_mean) / train_std

    # Test anomaly statistics
    test_anomaly_count = int(np.sum(test_labels == 1))
    test_anomaly_ratio = test_anomaly_count / len(test_labels) if len(test_labels) > 0 else 0

    # Compute mean segment length of test anomalies
    segment_lengths = []
    in_segment = False
    seg_start = 0
    for i, lbl in enumerate(test_labels):
        if lbl == 1 and not in_segment:
            in_segment = True
            seg_start = i
        elif lbl != 1 and in_segment:
            in_segment = False
            segment_lengths.append(i - seg_start)
    if in_segment:
        segment_lengths.append(len(test_labels) - seg_start)
    segment_len_mean = float(np.mean(segment_lengths)) if segment_lengths else 0.0

    # Check training for anomalies (should all be 0)
    train_has_anomalies = bool(np.any(train_labels != 0))

    stats = {
        'n_features': n_features,
        'train_len': len(train_data),
        'test_len': len(test_data),
        'test_anomaly_count': test_anomaly_count,
        'test_anomaly_ratio': round(test_anomaly_ratio, 6),
        'segment_len_mean': round(segment_len_mean, 2),
        'train_has_anomalies': train_has_anomalies,
    }

    return train_norm, test_norm, train_mean, train_std, stats


def process_dataset(filename, logger):
    """Process a single dataset: load, split, normalize, save."""
    filepath = os.path.join(DATA_DIR, filename)
    dataset_name = filename.replace('.csv', '')

    # Use existing data_loader logic
    train_data, train_labels, train_idxs, test_data, test_labels, test_idxs = \
        load_and_split_data(filepath, logger)

    if len(train_data) == 0 or len(test_data) == 0:
        logger.error(f"Empty data for {filename}, skipping.")
        return None

    train_norm, test_norm, train_mean, train_std, stats = \
        compute_stats(train_data, train_labels, test_data, test_labels)

    # Save
    out_dir = os.path.join(PROCESSED_DIR, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, 'train.npy'), train_norm)
    np.save(os.path.join(out_dir, 'test.npy'), test_norm)
    np.save(os.path.join(out_dir, 'test_labels.npy'), test_labels.astype(np.int32))
    np.save(os.path.join(out_dir, 'train_mean.npy'), train_mean)
    np.save(os.path.join(out_dir, 'train_std.npy'), train_std)

    with open(os.path.join(out_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Processed {dataset_name}: features={stats['n_features']}, "
                f"train={stats['train_len']}, test={stats['test_len']}, "
                f"test_anom_ratio={stats['test_anomaly_ratio']:.4f}, "
                f"train_has_anomalies={stats['train_has_anomalies']}")

    return dataset_name, stats


def run_preprocessing(logger=None):
    """Main entry: preprocess all datasets."""
    if logger is None:
        logger = get_logger()

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    logger.info(f"Preprocessing {len(DATASET_FILES)} datasets from {DATA_DIR}")

    results = {}
    for filename in DATASET_FILES:
        result = process_dataset(filename, logger)
        if result is not None:
            name, stats = result
            results[name] = stats

    logger.info(f"Preprocessing complete: {len(results)}/{len(DATASET_FILES)} datasets processed.")
    return results


if __name__ == '__main__':
    run_preprocessing()
