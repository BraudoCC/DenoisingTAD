"""Classify test anomalies into segment anomalies and point anomalies."""

import numpy as np
from config import SEGMENT_MIN_LENGTH, POINT_MAX_LENGTH


def classify_anomalies(test_labels):
    """
    Classify test anomaly points into segment and point anomalies.

    Args:
        test_labels: np.array of shape (T,), 0=normal, 1=anomaly

    Returns:
        segment_anomalies: list of dicts [{'start': int, 'end': int, 'length': int}, ...]
        point_anomalies: list of dicts [{'position': int}, ...]
        stats: dict with counts and summary info
    """
    labels = np.asarray(test_labels)
    anomaly_positions = np.where(labels == 1)[0]

    if len(anomaly_positions) == 0:
        return [], [], {
            'total_anomaly_points': 0,
            'segment_count': 0,
            'point_count': 0,
            'segment_lengths': [],
        }

    # Group consecutive anomaly points into runs
    segments_raw = []
    run_start = anomaly_positions[0]
    run_prev = anomaly_positions[0]

    for pos in anomaly_positions[1:]:
        if pos == run_prev + 1:
            run_prev = pos
        else:
            segments_raw.append((run_start, run_prev))
            run_start = pos
            run_prev = pos
    segments_raw.append((run_start, run_prev))

    # Classify each run
    segment_anomalies = []
    point_anomalies = []
    segment_lengths = []

    for start, end in segments_raw:
        length = end - start + 1
        if length >= SEGMENT_MIN_LENGTH:
            segment_anomalies.append({'start': int(start), 'end': int(end), 'length': int(length)})
            segment_lengths.append(length)
        else:
            # Short segments (<=2) treated as point anomalies
            for pos in range(start, end + 1):
                point_anomalies.append({'position': int(pos)})

    stats = {
        'total_anomaly_points': int(len(anomaly_positions)),
        'segment_count': int(len(segment_anomalies)),
        'point_count': int(len(point_anomalies)),
        'segment_lengths': [int(l) for l in segment_lengths],
        'segment_len_mean': float(np.mean(segment_lengths)) if segment_lengths else 0.0,
        'segment_len_median': float(np.median(segment_lengths)) if segment_lengths else 0.0,
    }

    return segment_anomalies, point_anomalies, stats
