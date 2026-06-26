"""Unified runner: train baseline model → produce anomaly scores → evaluate."""

import os
import sys
import shutil
import json
import logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baselines.dataloader import create_dataloaders
from baselines.metrics import compute_vus_pr


def get_logger():
    logger = logging.getLogger('baseline_runner')
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def evaluate_scores(score_df):
    """Compute VUS-PR from score DataFrame."""
    y_true = score_df['y_true'].values
    y_score = score_df['score'].values
    vus = compute_vus_pr(y_true, y_score)
    return {'vus_pr': float(vus) if not np.isnan(vus) else float('nan')}


def compute_recon_stats(train_arr, test_arr):
    """Compute per-column statistics from reconstruction arrays."""
    def _stats(arr, prefix, cols):
        out = {}
        for i, c in enumerate(cols):
            col = arr[:, i]
            out[f'{prefix}_{c}_min'] = float(np.min(col))
            out[f'{prefix}_{c}_median'] = float(np.median(col))
            out[f'{prefix}_{c}_max'] = float(np.max(col))
        return out

    stats = {}
    stats.update(_stats(train_arr, 'train', ['origin', 'rec', 'score']))
    stats.update(_stats(test_arr, 'test', ['origin', 'rec', 'score']))

    # Score stats split by label
    test_labels = test_arr[:, 3]
    test_scores = test_arr[:, 2]
    anom_mask = test_labels == 1
    norm_mask = test_labels == 0

    if anom_mask.any():
        stats['test_anomaly_score_min'] = float(np.min(test_scores[anom_mask]))
        stats['test_anomaly_score_max'] = float(np.max(test_scores[anom_mask]))
    else:
        stats['test_anomaly_score_min'] = float('nan')
        stats['test_anomaly_score_max'] = float('nan')

    if norm_mask.any():
        stats['test_normal_score_min'] = float(np.min(test_scores[norm_mask]))
        stats['test_normal_score_max'] = float(np.max(test_scores[norm_mask]))
    else:
        stats['test_normal_score_min'] = float('nan')
        stats['test_normal_score_max'] = float('nan')

    return stats


def run_baseline(model_cls, model_kwargs, processed_dir, dataset_name,
                 seq_len=96, stride=1, batch_size=128, test_batch_size=256,
                 epochs=10, device='cpu', logger=None):
    """
    Run a single baseline model on a single dataset.

    Args:
        model_cls: model class (e.g., PatchTST)
        model_kwargs: dict of constructor args (seq_len, input_dim, epochs, ...)
        processed_dir: path to processed_u/
        dataset_name: name of dataset subdirectory
        seq_len: sliding window length
        stride: sliding window stride
        batch_size: training batch size
        epochs: training epochs (passed to model)
        device: 'cpu' or 'cuda'

    Returns:
        dict with keys: dataset, score_df, metrics
    """
    if logger is None:
        logger = get_logger()

    logger.info(f"Running on {dataset_name} (seq_len={seq_len}, stride={stride})")

    # Create dataloaders
    train_ds, train_loader, test_ds, test_loader = create_dataloaders(
        processed_dir, dataset_name,
        seq_len=seq_len, stride=stride, pred_len=0,
        batch_size=batch_size, test_batch_size=test_batch_size,
        device=device
    )

    # Build model
    base_kwargs = dict(
        seq_len=seq_len,
        input_dim=1,  # univariate
        epochs=epochs,
        batch_size=batch_size,
        use_cuda=(device == 'cuda'),
    )
    # model_kwargs overrides base if same key present
    base_kwargs.update(model_kwargs)
    model = model_cls(**base_kwargs)

    # Train
    logger.info("Training...")
    model.fit(train_loader)

    # Inference
    logger.info("Inference...")
    score_df = model.decision_function(test_loader)

    # Save reconstruction arrays at best checkpoint
    logger.info("Saving reconstructions...")
    train_arr = model.get_reconstruction_array(train_loader)
    test_arr = model.get_reconstruction_array(test_loader)

    # Cleanup checkpoint dir
    if model.checkpoint_dir and os.path.exists(model.checkpoint_dir):
        shutil.rmtree(model.checkpoint_dir)

    # Evaluate
    metrics = evaluate_scores(score_df)
    logger.info(f"VUS-PR={metrics['vus_pr']:.4f}")

    # Compute per-column statistics
    recon_stats = compute_recon_stats(train_arr, test_arr)
    recon_stats['vus_pr'] = metrics['vus_pr']

    return {
        'dataset': dataset_name,
        'score_df': score_df,
        'metrics': metrics,
        'train_recon': train_arr,
        'test_recon': test_arr,
        'recon_stats': recon_stats,
    }


def run_on_targets(model_cls, model_kwargs, processed_dir, target_file,
                   seq_len=96, stride=1, batch_size=128, test_batch_size=256,
                   epochs=10, device='cpu', output_dir=None, max_datasets=None,
                   logger=None):
    """
    Run baseline on all target datasets listed in target_file.

    Args:
        output_dir: if set, saves per-dataset score CSVs and metrics summary
        max_datasets: limit to first N datasets (for quick testing)
    """
    if logger is None:
        logger = get_logger()

    with open(target_file) as f:
        targets = [line.strip() for line in f if line.strip()]

    if max_datasets:
        targets = targets[:max_datasets]

    logger.info(f"Running on {len(targets)} target datasets")

    all_metrics = []
    for i, ds_name in enumerate(targets):
        try:
            result = run_baseline(
                model_cls, model_kwargs, processed_dir, ds_name,
                seq_len=seq_len, stride=stride, batch_size=batch_size,
                test_batch_size=test_batch_size,
                epochs=epochs, device=device, logger=logger
            )
            all_metrics.append({'dataset': ds_name, **result['metrics']})

            if output_dir:
                ds_dir = os.path.join(output_dir, ds_name)
                os.makedirs(ds_dir, exist_ok=True)
                result['score_df'].to_csv(os.path.join(ds_dir, 'scores.csv'), index=False)
                pd.DataFrame(result['train_recon'],
                             columns=['original', 'reconstructed', 'score', 'label']).to_csv(
                    os.path.join(ds_dir, 'train_recon.csv'), index=False)
                pd.DataFrame(result['test_recon'],
                             columns=['original', 'reconstructed', 'score', 'label']).to_csv(
                    os.path.join(ds_dir, 'test_recon.csv'), index=False)
                pd.DataFrame([result['recon_stats']]).to_csv(
                    os.path.join(ds_dir, 'stats.csv'), index=False)

            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(targets)}")

        except Exception as e:
            logger.error(f"Failed on {ds_name}: {e}")
            all_metrics.append({'dataset': ds_name, 'vus_pr': float('nan')})

    # Summary
    metrics_df = pd.DataFrame(all_metrics)
    valid = metrics_df.dropna(subset=['vus_pr'])
    logger.info(f"Completed: {len(valid)}/{len(targets)} successful")
    if len(valid) > 0:
        logger.info(f"Mean VUS-PR: {valid['vus_pr'].mean():.4f}")

    if output_dir:
        metrics_df.to_csv(os.path.join(output_dir, 'metrics_summary.csv'), index=False)

    return metrics_df
