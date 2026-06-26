"""Point anomaly matching: spike-score based sliding window on training set."""

import numpy as np
from config import POINT_CONTEXT_WINDOW, TOP_M_DIMS, MATCH_TOP_K


def compute_spike_scores(data, center_idx, window, mad_vals):
    """
    Compute spike score for each dimension at a given center point.

    spike_d = |x_d[center] - median(x_d[center-w:center+w])| / MAD_d

    Returns array of shape (n_dims,), with NaN for MAD=0 dimensions.
    """
    n_dims = data.shape[1]
    T = len(data)
    scores = np.full(n_dims, np.nan)

    ctx_start = max(0, center_idx - window)
    ctx_end = min(T, center_idx + window + 1)

    for d in range(n_dims):
        if mad_vals[d] < 1e-10:
            continue  # skip constant dimensions
        ctx = data[ctx_start:ctx_end, d]
        median_val = np.median(ctx)
        spike = abs(data[center_idx, d] - median_val) / mad_vals[d]
        scores[d] = spike

    return scores


def get_top_dims(spike_scores, top_m=TOP_M_DIMS):
    """Get top-m dimensions with highest spike scores, excluding NaN."""
    valid = [(d, spike_scores[d]) for d in range(len(spike_scores))
             if not np.isnan(spike_scores[d])]
    valid.sort(key=lambda x: x[1], reverse=True)
    top_dims = [d for d, _ in valid[:min(top_m, len(valid))]]
    return top_dims


def match_point(point_pos, test_data, train_data, mad_vals, window=POINT_CONTEXT_WINDOW):
    """
    For a single point anomaly, find top-K matching points in training data
    based on spike score similarity on the anomaly's signature dimensions.

    Args:
        point_pos: int, position of point anomaly in test
        test_data: np.array (T_test, n_features)
        train_data: np.array (T_train, n_features)
        mad_vals: np.array (n_features,), MAD per dimension from training
        window: context window radius

    Returns:
        dict with anomaly info and top_matches
    """
    # Compute spike scores at the anomaly point
    test_spike = compute_spike_scores(test_data, point_pos, window, mad_vals)
    top_dims = get_top_dims(test_spike)

    if len(top_dims) == 0:
        return {
            'test_position': int(point_pos),
            'signature_dims': [],
            'top_matches': [],
        }

    # Scan training with the same spike score function
    T_train = len(train_data)
    match_scores = []

    for t in range(window, T_train - window):
        train_spike = compute_spike_scores(train_data, t, window, mad_vals)

        # Compute match score as mean spike score on signature dimensions
        dim_scores = [train_spike[d] for d in top_dims if not np.isnan(train_spike[d])]
        if not dim_scores:
            continue

        match_score = float(np.mean(dim_scores))
        match_scores.append({
            'train_position': t,
            'match_score': round(match_score, 6),
            'spike_profile': {str(d): round(float(train_spike[d]), 6)
                              for d in top_dims if not np.isnan(train_spike[d])},
        })

    if not match_scores:
        return {
            'test_position': int(point_pos),
            'signature_dims': [int(d) for d in top_dims],
            'top_matches': [],
        }

    # Sort by match score descending, take top-K
    match_scores.sort(key=lambda x: x['match_score'], reverse=True)

    # Remove overlapping matches (keep highest score when windows overlap)
    final_matches = []
    used_positions = set()
    for m in match_scores:
        if len(final_matches) >= MATCH_TOP_K:
            break
        # Check overlap within ±window
        overlap = any(abs(m['train_position'] - p) < window
                      for p in used_positions)
        if not overlap:
            final_matches.append(m)
            used_positions.add(m['train_position'])

    return {
        'test_position': int(point_pos),
        'signature_dims': [int(d) for d in top_dims],
        'top_matches': final_matches,
    }


def run_point_matching(point_anomalies, test_data, train_data, train_std):
    """
    Match all point anomalies against training data.

    Args:
        point_anomalies: list from anomaly_classifier
        test_data: np.array (T_test, n_features)
        train_data: np.array (T_train, n_features)
        train_std: np.array (n_features,), std from training (MAD proxy)

    Returns:
        list of dicts
    """
    # Use MAD (median absolute deviation) from training as denominator
    # Since data is normalized, ~1.4826 * MAD ≈ std for normal distribution
    # We use std as a reasonable scale measure; for robustness, compute actual MAD
    train_median = np.median(train_data, axis=0)
    mad_vals = np.median(np.abs(train_data - train_median), axis=0)
    mad_vals[mad_vals < 1e-10] = 0.0  # mark constant dims

    all_matches = []
    for pt in point_anomalies:
        match_result = match_point(
            pt['position'], test_data, train_data, mad_vals
        )
        all_matches.append(match_result)

    return all_matches
