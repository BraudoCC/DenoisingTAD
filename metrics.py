"""Evaluation metrics for time-series anomaly detection.

The implementation follows the metric set used by TSB-AD while keeping the
public interface local to TSADGym. Scores are assumed to be larger for more
anomalous points.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn import metrics as sk_metrics


EPS = 1e-15

TSAD_METRIC_COLUMNS = [
    "auc_pr",
    "auc_roc",
    "vus_pr",
    "vus_roc",
    "standard_f1",
    "pa_f1",
    "event_based_f1",
    "r_based_f1",
    "affiliation_f",
]

TSAD_PRED_METRIC_COLUMNS = [
    "vus_recall",
    "vus_precision",
    "vus_f",
]


def evaluate_tsad_scores(
    labels: Sequence[int],
    score: Sequence[float],
    pred: Optional[Sequence[int]] = None,
    sliding_window: int = 100,
    n_thresholds: int = 250,
) -> Dict[str, float]:
    """Compute the default TSADGym anomaly detection metric set.

    Args:
        labels: Binary ground-truth labels, where 1 means anomaly.
        score: Continuous anomaly scores. Higher values mean more anomalous.
        pred: Optional binary prediction. If omitted, F1-like metrics use an
            oracle threshold search over the provided scores.
        sliding_window: Maximum tolerance window for VUS metrics.
        n_thresholds: Number of score thresholds used by VUS metrics.

    Returns:
        A dictionary with snake_case metric names suitable for logging/CSV.
    """
    y_true, y_score = _prepare_arrays(labels, score)
    y_pred = _prepare_pred(pred, len(y_true)) if pred is not None else None

    out = {
        "auc_pr": safe_average_precision(y_true, y_score),
        "auc_roc": safe_roc_auc(y_true, y_score),
        "standard_f1": point_f1(y_true, y_score, y_pred),
        "pa_f1": point_adjusted_f1(y_true, y_score, y_pred),
        "event_based_f1": event_based_f1(y_true, y_score, y_pred),
        "r_based_f1": range_based_f1(y_true, y_score, y_pred),
        "affiliation_f": affiliation_f1(y_true, y_score, y_pred),
    }
    vus_roc, vus_pr = vus_auc(
        y_true,
        y_score,
        sliding_window=sliding_window,
        n_thresholds=n_thresholds,
    )
    out["vus_roc"] = vus_roc
    out["vus_pr"] = vus_pr
    return out


def evaluate_tsad_predictions(
    labels: Sequence[int],
    score: Sequence[float],
    pred: Sequence[int],
    sliding_window: int = 100,
) -> Dict[str, float]:
    """Evaluate an already thresholded anomaly prediction."""
    out = evaluate_tsad_scores(
        labels=labels,
        score=score,
        pred=pred,
        sliding_window=sliding_window,
    )
    y_true, _ = _prepare_arrays(labels, score)
    y_pred = _prepare_pred(pred, len(y_true))
    recall, precision, f_score = vus_prediction(
        y_true,
        y_pred,
        sliding_window=sliding_window,
    )
    out.update({
        "vus_recall": recall,
        "vus_precision": precision,
        "vus_f": f_score,
    })
    return out


def get_metrics(
    score: Sequence[float],
    labels: Sequence[int],
    slidingWindow: int = 100,
    pred: Optional[Sequence[int]] = None,
    version: str = "opt",
    thre: int = 250,
) -> Dict[str, float]:
    """TSB-AD-compatible metric names.

    `version` is accepted for API compatibility. TSADGym uses one local VUS
    implementation for both `opt` and `opt_mem` modes.
    """
    del version
    metrics = evaluate_tsad_scores(
        labels=labels,
        score=score,
        pred=pred,
        sliding_window=slidingWindow,
        n_thresholds=thre,
    )
    return {
        "AUC-PR": metrics["auc_pr"],
        "AUC-ROC": metrics["auc_roc"],
        "VUS-PR": metrics["vus_pr"],
        "VUS-ROC": metrics["vus_roc"],
        "Standard-F1": metrics["standard_f1"],
        "PA-F1": metrics["pa_f1"],
        "Event-based-F1": metrics["event_based_f1"],
        "R-based-F1": metrics["r_based_f1"],
        "Affiliation-F": metrics["affiliation_f"],
    }


def get_metrics_pred(
    score: Sequence[float],
    labels: Sequence[int],
    pred: Sequence[int],
    slidingWindow: int = 100,
) -> Dict[str, float]:
    """TSB-AD-compatible metric names for binary predictions."""
    metrics = evaluate_tsad_predictions(
        labels=labels,
        score=score,
        pred=pred,
        sliding_window=slidingWindow,
    )
    return {
        "Standard-F1": metrics["standard_f1"],
        "PA-F1": metrics["pa_f1"],
        "Event-based-F1": metrics["event_based_f1"],
        "R-based-F1": metrics["r_based_f1"],
        "Affiliation-F": metrics["affiliation_f"],
        "VUS-Recall": metrics["vus_recall"],
        "VUS-Precision": metrics["vus_precision"],
        "VUS-F": metrics["vus_f"],
    }


def safe_roc_auc(labels: np.ndarray, score: np.ndarray) -> float:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return math.nan
    return float(sk_metrics.roc_auc_score(labels, score))


def safe_average_precision(labels: np.ndarray, score: np.ndarray) -> float:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return math.nan
    return float(sk_metrics.average_precision_score(labels, score))


def point_f1(
    labels: np.ndarray,
    score: np.ndarray,
    preds: Optional[np.ndarray] = None,
) -> float:
    if len(labels) == 0 or np.sum(labels) == 0:
        return math.nan
    if preds is not None:
        return _binary_f1(labels, preds)

    precision, recall, _ = sk_metrics.precision_recall_curve(labels, score)
    f1_scores = 2 * precision * recall / (precision + recall + EPS)
    return float(np.nanmax(f1_scores)) if len(f1_scores) else math.nan


def point_adjusted_f1(
    labels: np.ndarray,
    score: np.ndarray,
    preds: Optional[np.ndarray] = None,
) -> float:
    if len(labels) == 0 or np.sum(labels) == 0:
        return math.nan
    if preds is not None:
        return _binary_f1(labels, adjust_predicts(labels, score, pred=preds))

    values = []
    for threshold in _threshold_grid(score, n_thresholds=100):
        raw_pred = score > threshold
        values.append(_binary_f1(labels, adjust_predicts(labels, score, pred=raw_pred)))
    return _nanmax(values)


def event_based_f1(
    labels: np.ndarray,
    score: np.ndarray,
    preds: Optional[np.ndarray] = None,
) -> float:
    true_events = ranges_from_binary(labels)
    if not true_events:
        return math.nan

    def compute(binary_pred: np.ndarray) -> float:
        tp = sum(binary_pred[start:end + 1].any() for start, end in true_events)
        event_recall = tp / len(true_events)
        point_precision = sk_metrics.precision_score(
            labels,
            binary_pred,
            zero_division=0,
        )
        return float(2 * event_recall * point_precision / (event_recall + point_precision + EPS))

    if preds is not None:
        return compute(preds)
    return _nanmax(compute(score > threshold) for threshold in _threshold_grid(score, 100))


def range_based_f1(
    labels: np.ndarray,
    score: np.ndarray,
    preds: Optional[np.ndarray] = None,
    alpha: float = 0.2,
) -> float:
    if len(labels) == 0 or np.sum(labels) == 0:
        return math.nan

    def compute(binary_pred: np.ndarray) -> float:
        r_recall, _, _ = range_recall(labels, binary_pred, alpha=alpha)
        r_precision, _, _ = range_recall(binary_pred, labels, alpha=0.0)
        if r_precision + r_recall == 0:
            return 0.0
        return float(2 * r_precision * r_recall / (r_precision + r_recall))

    if preds is not None:
        return compute(preds)
    return _nanmax(compute(score > threshold) for threshold in _threshold_grid(score, 100))


def affiliation_f1(
    labels: np.ndarray,
    score: np.ndarray,
    preds: Optional[np.ndarray] = None,
) -> float:
    if len(labels) == 0 or np.sum(labels) == 0:
        return math.nan

    def compute(binary_pred: np.ndarray) -> float:
        exact_value = _tsb_affiliation_f1(labels, binary_pred)
        if not math.isnan(exact_value):
            return exact_value
        return _event_iou_affiliation_f1(labels, binary_pred)

    if preds is not None:
        return compute(preds)
    return _nanmax(compute(score > threshold) for threshold in _threshold_grid(score, 100))


def adjust_predicts(
    labels: np.ndarray,
    score: np.ndarray,
    threshold: Optional[float] = None,
    pred: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply point adjustment used by many TSAD papers.

    Once a true anomaly segment is detected, the whole true segment is marked as
    predicted anomaly.
    """
    if len(score) != len(labels):
        raise ValueError("score and labels must have the same length.")
    predict = (score > threshold) if pred is None else np.asarray(pred).astype(bool).copy()
    actual = labels > 0
    anomaly_state = False

    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if not actual[j]:
                    break
                predict[j] = True
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    return predict.astype(int)


def range_recall(
    labels: Sequence[int],
    preds: Sequence[int],
    alpha: float,
) -> Tuple[float, float, float]:
    """Compute range recall with existence, overlap, and cardinality rewards."""
    pred_arr = np.asarray(preds).astype(int)
    pred_positions = set(np.where(pred_arr > 0)[0].tolist())
    pred_ranges = ranges_from_binary(pred_arr)
    label_ranges = ranges_from_binary(labels)
    if not label_ranges:
        return 0.0, 0.0, 0.0

    existence = sum(pred_arr[start:end + 1].any() for start, end in label_ranges)
    overlap = 0.0
    for anomaly_range in label_ranges:
        overlap += (
            _weighted_overlap(anomaly_range, pred_positions)
            * _cardinality_factor(anomaly_range, pred_ranges)
        )

    score = alpha * existence + (1.0 - alpha) * overlap
    n_ranges = len(label_ranges)
    return float(score / n_ranges), float(existence / n_ranges), float(overlap / n_ranges)


def ranges_from_binary(labels: Sequence[int]) -> List[Tuple[int, int]]:
    arr = np.asarray(labels) > 0
    if len(arr) == 0:
        return []
    padded = np.concatenate([[False], arr, [False]])
    starts = np.where(np.diff(padded.astype(int)) == 1)[0]
    ends = np.where(np.diff(padded.astype(int)) == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def vus_auc(
    labels: Sequence[int],
    score: Sequence[float],
    sliding_window: int = 100,
    n_thresholds: int = 250,
) -> Tuple[float, float]:
    y_true, y_score = _prepare_arrays(labels, score)
    if len(y_true) == 0 or np.sum(y_true) == 0 or len(np.unique(y_true)) < 2:
        return math.nan, math.nan

    auc_values = []
    ap_values = []
    for window in range(max(0, int(sliding_window)) + 1):
        auc_value, ap_value = range_auc(
            y_true,
            y_score,
            window=window,
            n_thresholds=n_thresholds,
        )
        auc_values.append(auc_value)
        ap_values.append(ap_value)
    return _nanmean(auc_values), _nanmean(ap_values)


def range_auc(
    labels: np.ndarray,
    score: np.ndarray,
    window: int = 0,
    n_thresholds: int = 250,
) -> Tuple[float, float]:
    ranges = ranges_from_binary(labels)
    if not ranges:
        return math.nan, math.nan

    labels_extended = extend_positive_range(labels, ranges, window)
    p_original = float(np.sum(labels))
    p_adjusted = max((p_original + np.sum(labels_extended)) / 2.0, EPS)
    n_adjusted = max(len(labels) - p_adjusted, EPS)
    thresholds = _quantile_thresholds(score, n_thresholds)

    tpr = [0.0]
    fpr = [0.0]
    precision = [1.0]
    extended_ranges = merge_extended_ranges(ranges, len(labels), window)

    for threshold in thresholds:
        pred = score >= threshold
        n_pred = np.sum(pred)
        tp = float(np.sum(labels_extended * pred))
        fp = max(float(n_pred) - tp, 0.0)
        existence = sum(pred[start:end + 1].any() for start, end in extended_ranges)
        existence_ratio = existence / len(extended_ranges) if extended_ranges else 0.0
        recall = min(tp / p_adjusted, 1.0)
        tpr.append(float(recall * existence_ratio))
        fpr.append(float(min(fp / n_adjusted, 1.0)))
        precision.append(float(tp / n_pred) if n_pred > 0 else 1.0)

    tpr.append(1.0)
    fpr.append(1.0)

    tpr_arr = np.asarray(tpr, dtype=float)
    fpr_arr = np.asarray(fpr, dtype=float)
    precision_arr = np.asarray(precision, dtype=float)
    auc_value = float(np.sum((fpr_arr[1:] - fpr_arr[:-1]) * (tpr_arr[1:] + tpr_arr[:-1]) / 2.0))
    ap_value = float(np.sum((tpr_arr[1:-1] - tpr_arr[:-2]) * precision_arr[1:]))
    return auc_value, ap_value


def vus_prediction(
    labels: Sequence[int],
    preds: Sequence[int],
    sliding_window: int = 100,
) -> Tuple[float, float, float]:
    y_true = np.asarray(labels).astype(int).reshape(-1)
    y_pred = np.asarray(preds).astype(int).reshape(-1)
    if len(y_true) != len(y_pred):
        raise ValueError("labels and preds must have the same length.")
    ranges = ranges_from_binary(y_true)
    if not ranges or np.sum(y_pred) == 0:
        return math.nan, math.nan, math.nan

    recall_values = []
    precision_values = []
    f_values = []
    for window in range(max(0, int(sliding_window)) + 1):
        labels_extended = extend_positive_range(y_true, ranges, window)
        p_original = float(np.sum(y_true))
        p_adjusted = max((p_original + np.sum(labels_extended)) / 2.0, EPS)
        tp = float(np.sum(labels_extended * y_pred))
        recall = min(tp / p_adjusted, 1.0)
        precision = tp / np.sum(y_pred)
        f_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        recall_values.append(recall)
        precision_values.append(precision)
        f_values.append(f_score)

    return _nanmean(recall_values), _nanmean(precision_values), _nanmean(f_values)


def extend_positive_range(
    labels: Sequence[int],
    ranges: Optional[List[Tuple[int, int]]] = None,
    window: int = 5,
) -> np.ndarray:
    arr = np.asarray(labels).astype(float).copy()
    ranges = ranges_from_binary(arr) if ranges is None else ranges
    length = len(arr)
    if window <= 0:
        return np.minimum(np.ones(length), arr)

    half = window // 2
    for start, end in ranges:
        right = np.arange(end + 1, min(end + half + 1, length))
        if len(right):
            arr[right] += np.sqrt(np.maximum(1 - (right - end) / window, 0))

        left = np.arange(max(start - half, 0), start)
        if len(left):
            arr[left] += np.sqrt(np.maximum(1 - (start - left) / window, 0))
    return np.minimum(np.ones(length), arr)


def merge_extended_ranges(
    ranges: List[Tuple[int, int]],
    length: int,
    window: int,
) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    half = window // 2
    merged = []
    current_start = max(ranges[0][0] - half, 0)
    current_end = min(ranges[0][1] + half, length - 1)
    for start, end in ranges[1:]:
        ext_start = max(start - half, 0)
        ext_end = min(end + half, length - 1)
        if ext_start <= current_end + 1:
            current_end = max(current_end, ext_end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = ext_start, ext_end
    merged.append((current_start, current_end))
    return merged


def _weighted_overlap(anomaly_range: Tuple[int, int], pred_positions: set) -> float:
    start, end = anomaly_range
    length = end - start + 1
    if length <= 0:
        return 0.0
    hit = sum(1 for idx in range(start, end + 1) if idx in pred_positions)
    return hit / length


def _cardinality_factor(
    anomaly_range: Tuple[int, int],
    pred_ranges: Iterable[Tuple[int, int]],
) -> float:
    start, end = anomaly_range
    overlaps = 0
    for pred_start, pred_end in pred_ranges:
        if pred_start <= end and start <= pred_end:
            overlaps += 1
    return 1.0 / overlaps if overlaps > 0 else 0.0

def _tsb_affiliation_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    """Use the original TSB-AD affiliation implementation when available."""
    tsb_root = Path(__file__).resolve().parents[2] / "tsad_repos" / "TSB-AD"
    if not tsb_root.exists():
        return math.nan
    try:
        if str(tsb_root) not in sys.path:
            sys.path.insert(0, str(tsb_root))
        from TSB_AD.evaluation.affiliation.generics import convert_vector_to_events
        from TSB_AD.evaluation.affiliation.metrics import pr_from_events

        events_pred = convert_vector_to_events(preds.astype(int).tolist())
        events_gt = convert_vector_to_events(labels.astype(int).tolist())
        if not events_gt:
            return math.nan
        if not events_pred:
            return 0.0
        affiliation_metrics = pr_from_events(events_pred, events_gt, (0, len(preds)))
        precision = affiliation_metrics["Affiliation_Precision"]
        recall = affiliation_metrics["Affiliation_Recall"]
        return float(2 * precision * recall / (precision + recall + EPS))
    except Exception:
        return math.nan


def _event_iou_affiliation_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    """Fallback event-affiliation score based on best temporal IoU."""
    true_events = ranges_from_binary(labels)
    pred_events = ranges_from_binary(preds)
    if not true_events:
        return math.nan
    if not pred_events:
        return 0.0

    precision = np.mean([
        max(_event_iou(pred_event, true_event) for true_event in true_events)
        for pred_event in pred_events
    ])
    recall = np.mean([
        max(_event_iou(true_event, pred_event) for pred_event in pred_events)
        for true_event in true_events
    ])
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _event_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return inter / union if union > 0 else 0.0


def _prepare_arrays(labels: Sequence[int], score: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(labels).astype(int).reshape(-1)
    y_score = np.asarray(score).astype(float).reshape(-1)
    if len(y_true) != len(y_score):
        raise ValueError("labels and score must have the same length.")
    finite = np.isfinite(y_score)
    if not np.all(finite):
        y_true = y_true[finite]
        y_score = y_score[finite]
    y_true = (y_true > 0).astype(int)
    return y_true, y_score


def _prepare_pred(pred: Sequence[int], expected_len: int) -> np.ndarray:
    y_pred = np.asarray(pred).astype(int).reshape(-1)
    if len(y_pred) != expected_len:
        raise ValueError("pred must have the same length as labels.")
    return (y_pred > 0).astype(int)


def _binary_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(sk_metrics.f1_score(labels, preds, zero_division=0))


def _threshold_grid(score: np.ndarray, n_thresholds: int) -> np.ndarray:
    if len(score) == 0:
        return np.asarray([], dtype=float)
    if np.min(score) == np.max(score):
        return np.asarray([float(np.min(score))])
    return np.linspace(np.min(score), np.max(score), n_thresholds)


def _quantile_thresholds(score: np.ndarray, n_thresholds: int) -> np.ndarray:
    if len(score) == 0:
        return np.asarray([], dtype=float)
    sorted_score = -np.sort(-score)
    positions = np.linspace(0, len(score) - 1, max(1, int(n_thresholds))).astype(int)
    return sorted_score[positions]


def _nanmax(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0 or np.all(np.isnan(arr)):
        return math.nan
    return float(np.nanmax(arr))


def _nanmean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0 or np.all(np.isnan(arr)):
        return math.nan
    return float(np.nanmean(arr))


__all__ = [
    "TSAD_METRIC_COLUMNS",
    "TSAD_PRED_METRIC_COLUMNS",
    "evaluate_tsad_scores",
    "evaluate_tsad_predictions",
    "get_metrics",
    "get_metrics_pred",
    "safe_roc_auc",
    "safe_average_precision",
    "point_f1",
    "point_adjusted_f1",
    "event_based_f1",
    "range_based_f1",
    "affiliation_f1",
    "vus_auc",
    "vus_prediction",
]
