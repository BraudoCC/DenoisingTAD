"""Batch iterators and score-to-DataFrame conversion for baseline models."""

import numpy as np
import pandas as pd
import torch


def iter_reconstruct_batches(loader):
    """Yield (input, target) pairs for reconstruction models."""
    for batch in loader:
        x = batch["feature"]
        yield x, x


def iter_forecast_batches(loader):
    """Yield (input, target) pairs for forecasting models."""
    for batch in loader:
        yield batch["feature"], batch["predict_target"]


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def aggregate_score_frame(ids, labels, scores):
    """Group per-timestep scores by time index (id), averaging when overlapping windows."""
    ids = _to_numpy(ids).reshape(-1)
    labels = _to_numpy(labels).reshape(-1)
    scores = _to_numpy(scores).reshape(-1)
    df = pd.DataFrame({
        "id": ids.astype(int),
        "y_true": labels.astype(int),
        "score": scores.astype(float),
    })
    return df.groupby("id", as_index=False).agg(
        y_true=("y_true", "first"),
        score=("score", "mean"),
    )


def sequence_score_frame(loader, scores):
    """Build per-timestamp score DataFrame from reconstruction model output."""
    ids_list, labels_list = [], []
    for batch in loader:
        ids_list.append(batch["id"])
        labels_list.append(batch["label"])
    return aggregate_score_frame(
        torch.cat(ids_list, dim=0),
        torch.cat(labels_list, dim=0),
        scores,
    )


def forecast_score_frame(loader, scores):
    """Build per-timestamp score DataFrame from forecasting model output."""
    ids_list, labels_list = [], []
    for batch in loader:
        ids_list.append(batch["predict_indices"])
        labels_list.append(batch["predict_label"])
    return aggregate_score_frame(
        torch.cat(ids_list, dim=0),
        torch.cat(labels_list, dim=0),
        scores,
    )


def reconstruction_array(loader, originals, reconstructions, scores):
    """
    Build per-timestep numpy array with 4 columns:
    [original, reconstructed, anomaly_score, label]

    All values are aggregated by time index (mean) to handle overlapping windows.
    """
    ids_list, labels_list = [], []
    for batch in loader:
        ids_list.append(batch["id"])
        labels_list.append(batch["label"])

    ids = _to_numpy(torch.cat(ids_list, dim=0)).reshape(-1)
    labels = _to_numpy(torch.cat(labels_list, dim=0)).reshape(-1)
    originals = _to_numpy(originals).reshape(-1)
    reconstructions = _to_numpy(reconstructions).reshape(-1)
    scores = _to_numpy(scores).reshape(-1)

    df = pd.DataFrame({
        "id": ids.astype(int),
        "label": labels.astype(int),
        "original": originals.astype(float),
        "reconstructed": reconstructions.astype(float),
        "score": scores.astype(float),
    })
    agg = df.groupby("id", as_index=False).agg(
        label=("label", "first"),
        original=("original", "mean"),
        reconstructed=("reconstructed", "mean"),
        score=("score", "mean"),
    )
    return agg[["original", "reconstructed", "score", "label"]].to_numpy(dtype=np.float32)
