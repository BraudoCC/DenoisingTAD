"""iForest self-check adapted for univariate TSB-AD-U data with lagged features."""

import os
import json
import numpy as np
import logging
from sklearn.ensemble import IsolationForest

from config import (
    PROCESSED_DIR_U, RESULTS_DIR_U,
    IFOREST_CONTAMINATION, IFOREST_RANDOM_STATE, IFOREST_TOP_K,
    DEFAULT_WINDOW_RADIUS, IFOREST_LAG_WINDOW
)


def get_logger():
    logger = logging.getLogger('u_method1')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def train_iforest(train_lagged, logger):
    """Train iForest on lagged feature matrix."""
    logger.info(f"  iForest on {train_lagged.shape[0]} samples x {train_lagged.shape[1]} lagged features")
    model = IsolationForest(
        contamination=IFOREST_CONTAMINATION,
        random_state=IFOREST_RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(train_lagged)

    raw_scores = -model.score_samples(train_lagged)
    score_min, score_max = raw_scores.min(), raw_scores.max()
    anomaly_scores = (raw_scores - score_min) / (score_max - score_min) if score_max > score_min else np.zeros_like(raw_scores)

    # Pad front with NaN for timesteps that don't have full lag window
    padded_scores = np.full(len(train_lagged) + IFOREST_LAG_WINDOW, np.nan)
    padded_scores[IFOREST_LAG_WINDOW:] = anomaly_scores

    return model, anomaly_scores, padded_scores


def extract_topk_segments(anomaly_scores, padded_scores, window_radius, top_k=IFOREST_TOP_K):
    """Extract top-K segments from lagged-aligned anomaly scores."""
    sorted_indices = np.argsort(anomaly_scores)[::-1]

    segments = []
    used = set()

    for idx in sorted_indices:
        if len(segments) >= top_k:
            break
        if idx in used:
            continue

        idx = int(idx)
        # Convert to original timestep (add lag offset)
        orig_idx = idx + IFOREST_LAG_WINDOW
        start = int(max(0, orig_idx - window_radius))
        end = int(min(len(padded_scores), orig_idx + window_radius + 1))

        # Overlap merge
        merged = False
        for seg in segments:
            overlap_start = max(start, seg['start'])
            overlap_end = min(end, seg['end'])
            if overlap_end > overlap_start:
                overlap_len = overlap_end - overlap_start
                seg_len = seg['end'] - seg['start']
                if seg_len > 0 and overlap_len > 0.5 * seg_len:
                    seg['start'] = int(min(seg['start'], start))
                    seg['end'] = int(max(seg['end'], end))
                    seg['center_idx'] = int((seg['start'] + seg['end']) // 2)
                    seg['score'] = float(max(seg['score'], anomaly_scores[idx]))
                    merged = True
                    break

        if not merged:
            segments.append({
                'center_idx': orig_idx,
                'start': start,
                'end': end,
                'score': float(anomaly_scores[idx]),
            })

        for j in range(start, end):
            used.add(j)

    return segments


def run_iforest_check(dataset_name, logger=None):
    if logger is None:
        logger = get_logger()

    data_dir = os.path.join(PROCESSED_DIR_U, dataset_name)
    train_lagged_path = os.path.join(data_dir, 'train_lagged.npy')
    stats_path = os.path.join(data_dir, 'stats.json')
    train_path = os.path.join(data_dir, 'train.npy')

    if not os.path.exists(train_lagged_path):
        logger.error(f"No lagged data for {dataset_name}")
        return None

    train_lagged = np.load(train_lagged_path)
    train_data = np.load(train_path)

    with open(stats_path) as f:
        stats = json.load(f)

    window_radius = int(max(stats.get('segment_len_mean', DEFAULT_WINDOW_RADIUS),
                            DEFAULT_WINDOW_RADIUS // 2))

    _, anomaly_scores, padded_scores = train_iforest(train_lagged, logger)
    segments = extract_topk_segments(anomaly_scores, padded_scores, window_radius)

    out_dir = os.path.join(RESULTS_DIR_U, 'method1', dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, 'anomaly_scores.npy'), padded_scores)
    with open(os.path.join(out_dir, 'topk_segments.json'), 'w') as f:
        json.dump(segments, f, indent=2)

    top_score = segments[0]['score'] if segments else 0.0
    logger.info(f"  M1 {dataset_name}: {len(segments)} segments, max_score={top_score:.4f}")

    return {'anomaly_scores': padded_scores, 'topk_segments': segments}


def run_all_iforest(logger=None):
    if logger is None:
        logger = get_logger()

    os.makedirs(os.path.join(RESULTS_DIR_U, 'method1'), exist_ok=True)

    datasets = sorted([d for d in os.listdir(PROCESSED_DIR_U)
                       if os.path.isdir(os.path.join(PROCESSED_DIR_U, d))])
    logger.info(f"Running iForest on {len(datasets)} univariate datasets")

    results = {}
    for ds_name in datasets:
        try:
            results[ds_name] = run_iforest_check(ds_name, logger)
        except Exception as e:
            logger.error(f"Failed M1 {ds_name}: {e}")

    logger.info(f"Method1 complete: {len(results)}/{len(datasets)}")
    return results


if __name__ == '__main__':
    run_all_iforest()
