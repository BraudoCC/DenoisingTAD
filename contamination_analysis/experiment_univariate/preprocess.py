"""Preprocess TSB-AD-U univariate datasets with lagged features for iForest."""

import os
import json
import numpy as np
import pandas as pd
import logging

from config import DATA_DIR_U, PROCESSED_DIR_U, TARGET_DATASETS_FILE, IFOREST_LAG_WINDOW


def get_logger():
    logger = logging.getLogger('u_preprocess')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def load_target_datasets():
    with open(TARGET_DATASETS_FILE, 'r') as f:
        return [line.strip() + '.csv' for line in f if line.strip()]


def load_and_split(filepath):
    """Load a TSB-AD-U CSV file and split into train/test."""
    df = pd.read_csv(filepath)
    data = df['Data'].to_numpy(dtype=np.float64)
    labels = df['Label'].to_numpy(dtype=np.float64)

    # Parse train_end from filename
    filename = os.path.basename(filepath)
    parts = filename.split('_')
    train_end = None
    for i, part in enumerate(parts):
        if part == 'tr':
            train_end = int(parts[i + 1])
            break
    if train_end is None:
        raise ValueError(f"Cannot parse train_end from: {filename}")

    train_data = data[:train_end]
    train_labels = labels[:train_end]
    test_data = data[train_end:]
    test_labels = labels[train_end:]

    return train_data, train_labels, test_data, test_labels


def build_lagged_features(series, lag_window):
    """Build lagged feature matrix from a 1D series for tree-based models."""
    T = len(series)
    if T <= lag_window:
        raise ValueError(f"Series length {T} <= lag_window {lag_window}")
    n_samples = T - lag_window
    X = np.zeros((n_samples, lag_window))
    for i in range(lag_window):
        X[:, i] = series[i:i + n_samples]
    return X


def process_dataset(filename, logger):
    """Process a single univariate dataset."""
    filepath = os.path.join(DATA_DIR_U, filename)
    dataset_name = filename.replace('.csv', '')

    train_data, train_labels, test_data, test_labels = load_and_split(filepath)

    # Z-score normalize
    train_mean = np.mean(train_data)
    train_std = np.std(train_data)
    if train_std < 1e-10:
        train_std = 1.0

    train_norm = (train_data - train_mean) / train_std
    test_norm = (test_data - train_mean) / train_std

    # Build lagged features for iForest
    train_lagged = build_lagged_features(train_norm, IFOREST_LAG_WINDOW)
    test_lagged = build_lagged_features(test_norm, IFOREST_LAG_WINDOW)

    # Statistics
    train_anomalies = int((train_labels != 0).sum())
    test_anomalies = int((test_labels == 1).sum())
    test_anomaly_ratio = test_anomalies / len(test_labels) if len(test_labels) > 0 else 0.0

    # Segment length mean (for window sizing in method1)
    segment_lengths = []
    in_seg = False
    seg_start = 0
    for i, lbl in enumerate(test_labels):
        if lbl == 1 and not in_seg:
            in_seg = True
            seg_start = i
        elif lbl != 1 and in_seg:
            in_seg = False
            segment_lengths.append(i - seg_start)
    if in_seg:
        segment_lengths.append(len(test_labels) - seg_start)
    seg_len_mean = float(np.mean(segment_lengths)) if segment_lengths else 0.0

    stats = {
        'train_len': len(train_data),
        'test_len': len(test_data),
        'train_anomalies': train_anomalies,
        'train_anomaly_ratio': train_anomalies / len(train_data) if len(train_data) > 0 else 0.0,
        'test_anomaly_count': test_anomalies,
        'test_anomaly_ratio': round(test_anomaly_ratio, 6),
        'segment_len_mean': round(seg_len_mean, 2),
        'train_has_anomalies': train_anomalies > 0,
    }

    # Save
    out_dir = os.path.join(PROCESSED_DIR_U, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, 'train.npy'), train_norm)
    np.save(os.path.join(out_dir, 'test.npy'), test_norm)
    np.save(os.path.join(out_dir, 'train_lagged.npy'), train_lagged)
    np.save(os.path.join(out_dir, 'test_lagged.npy'), test_lagged)
    np.save(os.path.join(out_dir, 'test_labels.npy'), test_labels.astype(np.int32))
    np.save(os.path.join(out_dir, 'train_mean.npy'), np.array([train_mean]))
    np.save(os.path.join(out_dir, 'train_std.npy'), np.array([train_std]))

    with open(os.path.join(out_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"  {dataset_name}: train={stats['train_len']}, test={stats['test_len']}, "
                f"anom={test_anomalies}, train_anom={train_anomalies}")

    return dataset_name, stats


def run_preprocessing(logger=None):
    if logger is None:
        logger = get_logger()

    os.makedirs(PROCESSED_DIR_U, exist_ok=True)
    files = load_target_datasets()
    logger.info(f"Preprocessing {len(files)} target datasets from TSB-AD-U")

    results = {}
    for filename in files:
        try:
            name, stats = process_dataset(filename, logger)
            results[name] = stats
        except Exception as e:
            logger.error(f"Failed {filename}: {e}")

    logger.info(f"Preprocessing complete: {len(results)}/{len(files)}")
    return results


if __name__ == '__main__':
    run_preprocessing()
