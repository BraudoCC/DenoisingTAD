"""Segment anomaly matching: DTW + Pearson sliding window on training set."""

import numpy as np
from scipy.spatial.distance import cdist
from config import MATCH_TOP_K, SLIDING_WINDOW_STRIDE


def pearson_similarity(query, window):
    """Mean Pearson correlation across all dimensions."""
    if query.ndim == 1:
        query = query[:, None]
    if window.ndim == 1:
        window = window[:, None]

    n_dims = query.shape[1]
    cors = []
    for d in range(n_dims):
        q = query[:, d]
        w = window[:, d]
        q_std = np.std(q)
        w_std = np.std(w)
        if q_std < 1e-10 or w_std < 1e-10:
            cors.append(0.0)
        else:
            corr = np.corrcoef(q, w)[0, 1]
            cors.append(0.0 if np.isnan(corr) else corr)
    return float(np.mean(cors))


def fast_dtw_distance(query, window):
    """
    Approximate DTW distance. Uses Euclidean distance between
    dimension-wise interpolated sequences as a fast proxy,
    since full DTW is O(L^2) per comparison.
    """
    if query.ndim == 1:
        query = query[:, None]
    if window.ndim == 1:
        window = window[:, None]

    n_dims = query.shape[1]
    dists = []
    for d in range(n_dims):
        q = query[:, d]
        w = window[:, d]
        # Use normalized Euclidean as a fast proxy for DTW
        dist = np.linalg.norm(q - w) / (np.sqrt(len(q)) + 1e-10)
        dists.append(dist)
    return float(np.mean(dists))


def match_segment(query, train_data, stride=SLIDING_WINDOW_STRIDE):
    """
    Sliding window search: find top-K matching windows in training data.

    Args:
        query: np.array (seg_len, n_features) - test anomaly segment
        train_data: np.array (T_train, n_features)
        stride: sliding window stride

    Returns:
        list of dicts [{start, end, dtw_dist, pearson_corr, combined_score}, ...] sorted by combined_score
    """
    seg_len = len(query)
    T_train = len(train_data)

    if seg_len > T_train:
        return []

    # Adaptive stride: cap windows to ~5000 for performance
    max_windows = 5000
    effective_stride = max(stride, (T_train - seg_len) // max_windows + 1)

    n_windows = (T_train - seg_len) // effective_stride + 1
    if n_windows <= 0:
        return []

    # Compute DTW distance and Pearson correlation for each window
    results = []
    for i in range(0, T_train - seg_len + 1, effective_stride):
        window = train_data[i:i + seg_len]

        dtw_d = fast_dtw_distance(query, window)
        pearson_r = pearson_similarity(query, window)

        results.append({
            'start': i,
            'end': i + seg_len,
            'dtw_dist': round(float(dtw_d), 6),
            'pearson_corr': round(float(pearson_r), 6),
        })

    # Normalize scores and compute combined score
    if not results:
        return []

    dtw_vals = np.array([r['dtw_dist'] for r in results])
    pearson_vals = np.array([r['pearson_corr'] for r in results])

    # DTW: lower is better. Pearson: higher is better.
    dtw_min, dtw_max = dtw_vals.min(), dtw_vals.max()
    pearson_min, pearson_max = pearson_vals.min(), pearson_vals.max()

    for r in results:
        # Normalize to [0,1] where 1 is best
        if dtw_max - dtw_min > 1e-10:
            dtw_norm = 1.0 - (r['dtw_dist'] - dtw_min) / (dtw_max - dtw_min)
        else:
            dtw_norm = 1.0

        if pearson_max - pearson_min > 1e-10:
            pearson_norm = (r['pearson_corr'] - pearson_min) / (pearson_max - pearson_min)
        else:
            pearson_norm = 0.5

        r['combined_score'] = round(float(0.5 * dtw_norm + 0.5 * pearson_norm), 6)

    # Sort by combined score descending and take top-K
    results.sort(key=lambda x: x['combined_score'], reverse=True)
    return results[:MATCH_TOP_K]


def run_segment_matching(segment_anomalies, test_data, train_data):
    """
    Match all segment anomalies against training data.

    Args:
        segment_anomalies: list from anomaly_classifier
        test_data: np.array (T_test, n_features)
        train_data: np.array (T_train, n_features)

    Returns:
        list of dicts, each containing anomaly info + matches
    """
    all_matches = []
    for i, seg in enumerate(segment_anomalies):
        query = test_data[seg['start']:seg['end'] + 1]
        matches = match_segment(query, train_data)

        all_matches.append({
            'anomaly_index': i,
            'test_start': seg['start'],
            'test_end': seg['end'],
            'test_length': seg['length'],
            'top_matches': matches,
        })

    return all_matches
