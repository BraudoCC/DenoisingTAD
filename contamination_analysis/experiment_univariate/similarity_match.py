"""1D cross-sequence similarity matching for univariate TSB-AD-U data."""

import os
import json
import numpy as np
import logging

from config import (
    PROCESSED_DIR_U, RESULTS_DIR_U,
    SEGMENT_MIN_LENGTH, POINT_MAX_LENGTH, POINT_CONTEXT_WINDOW,
    MATCH_TOP_K
)


def get_logger():
    logger = logging.getLogger('u_method2')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


# ---- Anomaly Classification ----

def classify_anomalies(test_labels):
    """Classify test anomalies into segment and point anomalies (1D)."""
    labels = np.asarray(test_labels)
    anomaly_positions = np.where(labels == 1)[0]
    if len(anomaly_positions) == 0:
        return [], [], {'total': 0, 'segment_count': 0, 'point_count': 0}

    # Group consecutive
    runs = []
    rs = anomaly_positions[0]
    rp = anomaly_positions[0]
    for p in anomaly_positions[1:]:
        if p == rp + 1:
            rp = p
        else:
            runs.append((rs, rp))
            rs = p
            rp = p
    runs.append((rs, rp))

    segments, points, seg_lens = [], [], []
    for s, e in runs:
        length = e - s + 1
        if length >= SEGMENT_MIN_LENGTH:
            segments.append({'start': int(s), 'end': int(e), 'length': int(length)})
            seg_lens.append(length)
        else:
            for p in range(s, e + 1):
                points.append({'position': int(p)})

    stats = {
        'total': int(len(anomaly_positions)),
        'segment_count': len(segments),
        'point_count': len(points),
        'segment_len_mean': float(np.mean(seg_lens)) if seg_lens else 0.0,
    }
    return segments, points, stats


# ---- Segment Anomaly Matching (1D) ----

def _pearson_1d(a, b):
    a_std, b_std = np.std(a), np.std(b)
    if a_std < 1e-10 or b_std < 1e-10:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def _euclidean_norm(a, b):
    return float(np.linalg.norm(a - b) / (np.sqrt(len(a)) + 1e-10))


def match_segment_1d(query, train_data, max_windows=5000):
    """Sliding window: find top-K matching windows in 1D training data."""
    seg_len = len(query)
    T = len(train_data)
    if seg_len > T:
        return []

    stride = max(1, (T - seg_len) // max_windows + 1)
    results = []
    for i in range(0, T - seg_len + 1, stride):
        window = train_data[i:i + seg_len]
        dtw_proxy = _euclidean_norm(query, window)
        pearson_r = _pearson_1d(query, window)
        results.append({'start': i, 'end': i + seg_len,
                        'dtw_dist': round(dtw_proxy, 6),
                        'pearson_corr': round(pearson_r, 6)})

    if not results:
        return []

    dtw_vals = np.array([r['dtw_dist'] for r in results])
    pearson_vals = np.array([r['pearson_corr'] for r in results])
    dtw_rng = dtw_vals.max() - dtw_vals.min()
    pearson_rng = pearson_vals.max() - pearson_vals.min()

    for r in results:
        dtw_n = 1.0 - (r['dtw_dist'] - dtw_vals.min()) / dtw_rng if dtw_rng > 1e-10 else 1.0
        p_n = (r['pearson_corr'] - pearson_vals.min()) / pearson_rng if pearson_rng > 1e-10 else 0.5
        r['combined_score'] = round(0.5 * dtw_n + 0.5 * p_n, 6)

    results.sort(key=lambda x: x['combined_score'], reverse=True)
    return results[:MATCH_TOP_K]


def run_segment_matching(segment_anomalies, test_data, train_data):
    all_matches = []
    for i, seg in enumerate(segment_anomalies):
        query = test_data[seg['start']:seg['end'] + 1]
        matches = match_segment_1d(query, train_data)
        all_matches.append({
            'anomaly_index': i,
            'test_start': seg['start'], 'test_end': seg['end'],
            'test_length': seg['length'],
            'top_matches': matches,
        })
    return all_matches


# ---- Point Anomaly Matching (1D) ----

def match_point_1d(test_data, train_data, point_positions, window=POINT_CONTEXT_WINDOW):
    """Match point anomalies using spike score in 1D."""
    # MAD from training
    train_median = np.median(train_data)
    mad = np.median(np.abs(train_data - train_median))
    if mad < 1e-10:
        mad = np.std(train_data) if np.std(train_data) > 1e-10 else 1.0

    T_train = len(train_data)

    all_matches = []
    for pt_pos in point_positions:
        pos = pt['position']
        ctx_s = max(0, pos - window)
        ctx_e = min(len(test_data), pos + window + 1)
        ctx = test_data[ctx_s:ctx_e]
        spike = abs(test_data[pos] - np.median(ctx)) / mad

        # Scan training
        scores = []
        for t in range(window, T_train - window):
            ctx_t = train_data[t - window:t + window + 1]
            s = abs(train_data[t] - np.median(ctx_t)) / mad
            scores.append({'train_position': t, 'match_score': round(float(s), 6)})

        scores.sort(key=lambda x: x['match_score'], reverse=True)
        # Remove overlapping
        final = []
        used = set()
        for s in scores:
            if len(final) >= MATCH_TOP_K:
                break
            if not any(abs(s['train_position'] - p) < window for p in used):
                final.append(s)
                used.add(s['train_position'])

        all_matches.append({
            'test_position': int(pos),
            'test_spike_score': round(float(spike), 6),
            'top_matches': final,
        })

    return all_matches


# ---- Main Runner ----

def run_method2(dataset_name, logger=None):
    if logger is None:
        logger = get_logger()

    data_dir = os.path.join(PROCESSED_DIR_U, dataset_name)
    test_labels = np.load(os.path.join(data_dir, 'test_labels.npy'))
    test_data = np.load(os.path.join(data_dir, 'test.npy'))
    train_data = np.load(os.path.join(data_dir, 'train.npy'))

    segments, points, cls_stats = classify_anomalies(test_labels)
    logger.info(f"  M2 {dataset_name}: {cls_stats['segment_count']} segs, {cls_stats['point_count']} pts")

    seg_matches = run_segment_matching(segments, test_data, train_data) if segments else []
    pt_matches = match_point_1d(test_data, train_data, points) if points else []

    out_dir = os.path.join(RESULTS_DIR_U, 'method2', dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, 'anomaly_classes.json'), 'w') as f:
        json.dump({'segments': segments, 'points': points, 'stats': cls_stats}, f, indent=2)
    with open(os.path.join(out_dir, 'segment_matches.json'), 'w') as f:
        json.dump(seg_matches, f, indent=2)
    with open(os.path.join(out_dir, 'point_matches.json'), 'w') as f:
        json.dump(pt_matches, f, indent=2)

    return {'classification': cls_stats, 'segment_matches': seg_matches, 'point_matches': pt_matches}


def run_all_method2(logger=None):
    if logger is None:
        logger = get_logger()

    os.makedirs(os.path.join(RESULTS_DIR_U, 'method2'), exist_ok=True)
    datasets = sorted([d for d in os.listdir(PROCESSED_DIR_U)
                       if os.path.isdir(os.path.join(PROCESSED_DIR_U, d))])

    logger.info(f"Running Method2 on {len(datasets)} univariate datasets")
    results = {}
    for ds_name in datasets:
        try:
            results[ds_name] = run_method2(ds_name, logger)
        except Exception as e:
            logger.error(f"Failed M2 {ds_name}: {e}")

    logger.info(f"Method2 complete: {len(results)}/{len(datasets)}")
    return results


if __name__ == '__main__':
    run_all_method2()
