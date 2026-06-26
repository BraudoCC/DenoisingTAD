import os
import json
import numpy as np
import logging
from sklearn.ensemble import IsolationForest

from config import (
    PROCESSED_DIR, RESULTS_DIR,
    IFOREST_CONTAMINATION, IFOREST_RANDOM_STATE,
    IFOREST_TOP_K, DEFAULT_WINDOW_RADIUS
)


def get_logger():
    logger = logging.getLogger('method1')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def train_iforest(train_data, logger):
    """Train Isolation Forest on training data. Returns model and per-timestep anomaly scores."""
    logger.info(f"Training iForest on {train_data.shape[0]} samples x {train_data.shape[1]} features")
    model = IsolationForest(
        contamination=IFOREST_CONTAMINATION,
        random_state=IFOREST_RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(train_data)

    # score_samples returns negative values; higher = more normal
    # Convert: higher = more anomalous
    raw_scores = -model.score_samples(train_data)

    # Normalize to [0, 1]
    score_min = raw_scores.min()
    score_max = raw_scores.max()
    if score_max - score_min > 0:
        anomaly_scores = (raw_scores - score_min) / (score_max - score_min)
    else:
        anomaly_scores = np.zeros_like(raw_scores)

    return model, anomaly_scores


def extract_topk_segments(anomaly_scores, window_radius, top_k=IFOREST_TOP_K):
    """Extract top-K highest anomaly score segments, with overlap merging."""

    # Get indices sorted by anomaly score (descending)
    sorted_indices = np.argsort(anomaly_scores)[::-1]

    segments = []
    used = set()

    for idx in sorted_indices:
        if len(segments) >= top_k:
            break
        if idx in used:
            continue

        idx = int(idx)
        start = int(max(0, idx - window_radius))
        end = int(min(len(anomaly_scores), idx + window_radius + 1))

        # Check overlap with existing segments (>50% overlap → merge)
        merged = False
        for i, seg in enumerate(segments):
            overlap_start = max(start, seg['start'])
            overlap_end = min(end, seg['end'])
            if overlap_end > overlap_start:
                overlap_len = overlap_end - overlap_start
                seg_len = seg['end'] - seg['start']
                if overlap_len > 0.5 * seg_len:
                    # Merge: expand existing segment
                    seg['start'] = int(min(seg['start'], start))
                    seg['end'] = int(max(seg['end'], end))
                    seg['center_idx'] = int((seg['start'] + seg['end']) // 2)
                    seg['score'] = float(max(seg['score'], float(anomaly_scores[idx])))
                    merged = True
                    break

        if not merged:
            segments.append({
                'center_idx': int(idx),
                'start': int(start),
                'end': int(end),
                'score': float(anomaly_scores[idx]),
            })

        # Mark window as used
        for j in range(start, end):
            used.add(j)

    return segments


def run_iforest_check(dataset_name, logger=None):
    """Run iForest self-check on a single dataset."""
    if logger is None:
        logger = get_logger()

    data_dir = os.path.join(PROCESSED_DIR, dataset_name)
    train_path = os.path.join(data_dir, 'train.npy')
    stats_path = os.path.join(data_dir, 'stats.json')

    if not os.path.exists(train_path):
        logger.error(f"Processed data not found for {dataset_name}")
        return None

    train_data = np.load(train_path)
    with open(stats_path) as f:
        stats = json.load(f)

    # Window radius: use test segment mean length, fallback to default
    window_radius = int(max(stats.get('segment_len_mean', DEFAULT_WINDOW_RADIUS),
                            DEFAULT_WINDOW_RADIUS // 2))

    # Train and score
    model, anomaly_scores = train_iforest(train_data, logger)

    # Extract top-K segments
    segments = extract_topk_segments(anomaly_scores, window_radius)

    # Save results
    out_dir = os.path.join(RESULTS_DIR, 'method1', dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, 'anomaly_scores.npy'), anomaly_scores)
    with open(os.path.join(out_dir, 'topk_segments.json'), 'w') as f:
        json.dump(segments, f, indent=2)

    logger.info(f"Method1 {dataset_name}: top-K segments extracted, "
                f"max_score={segments[0]['score']:.4f}" if segments else
                f"Method1 {dataset_name}: no segments extracted")

    return {
        'anomaly_scores': anomaly_scores,
        'topk_segments': segments,
    }


def run_all_iforest(logger=None):
    """Run iForest check on all processed datasets."""
    if logger is None:
        logger = get_logger()

    os.makedirs(os.path.join(RESULTS_DIR, 'method1'), exist_ok=True)

    # Find all processed datasets
    processed_datasets = sorted(os.listdir(PROCESSED_DIR))
    logger.info(f"Running iForest check on {len(processed_datasets)} datasets")

    results = {}
    for ds_name in processed_datasets:
        ds_dir = os.path.join(PROCESSED_DIR, ds_name)
        if not os.path.isdir(ds_dir):
            continue
        result = run_iforest_check(ds_name, logger)
        if result is not None:
            results[ds_name] = result

    logger.info(f"Method1 complete: {len(results)} datasets processed.")
    return results


if __name__ == '__main__':
    run_all_iforest()
