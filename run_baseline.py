#!/usr/bin/env python3
"""Run baseline experiment from a YAML config file.

Usage:
    python run_baseline.py --config baselines/configs/patchtst.yml
    python run_baseline.py --config baselines/configs/patchtst.yml --max_datasets 5
"""

import os
import sys
import yaml
import logging
import argparse
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines.runner import run_on_targets


def setup_logger(name, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
    return logger


def load_config(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_model_class(model_name):
    """Dynamically import model class from baselines.models."""
    module = importlib.import_module(f'baselines.models.{model_name}')
    return getattr(module, model_name)


def main():
    parser = argparse.ArgumentParser(description='Run baseline experiment')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--max_datasets', type=int, default=None,
                        help='Override max_datasets from config (limit number of datasets)')
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    logger = setup_logger('run_baseline')

    exp = cfg['experiment']
    data_cfg = cfg['data']
    train_cfg = cfg['training']
    model_cfg = cfg['model']

    logger.info(f"Experiment: {exp['name']}")
    logger.info(f"Model: {exp['model']}")
    logger.info(f"Device: {exp['device']}")

    # Resolve paths relative to project root
    root = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(root, exp['processed_dir'])
    target_file = os.path.join(root, exp['target_file'])
    output_dir = os.path.join(root, exp['output_dir'])
    os.makedirs(output_dir, exist_ok=True)

    # Save resolved config for reproducibility
    import json
    resolved_cfg = {
        'experiment': exp,
        'data': data_cfg,
        'training': train_cfg,
        'model': model_cfg,
        'resolved_paths': {
            'processed_dir': processed_dir,
            'target_file': target_file,
            'output_dir': output_dir,
        }
    }
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(resolved_cfg, f, indent=2)

    # Load model class
    model_cls = get_model_class(exp['model'])

    # Prepare model kwargs - merge training control flags into model kwargs
    model_kwargs = dict(model_cfg)
    model_kwargs.setdefault('early_stopping', train_cfg.get('early_stopping', False))
    model_kwargs.setdefault('patience', train_cfg.get('patience', 3))

    # Max datasets: CLI override > config > None
    max_datasets = args.max_datasets
    if max_datasets is None:
        max_datasets = cfg.get('max_datasets', None)

    # Run
    metrics_df = run_on_targets(
        model_cls=model_cls,
        model_kwargs=model_kwargs,
        processed_dir=processed_dir,
        target_file=target_file,
        seq_len=data_cfg['seq_len'],
        stride=data_cfg.get('stride', 1),
        batch_size=data_cfg['batch_size'],
        test_batch_size=data_cfg.get('test_batch_size', data_cfg['batch_size'] * 2),
        epochs=train_cfg['epochs'],
        device=exp['device'],
        output_dir=output_dir,
        max_datasets=max_datasets,
        logger=logger,
    )

    # Save final metrics
    metrics_path = os.path.join(output_dir, 'metrics_summary.csv')
    metrics_df.to_csv(metrics_path, index=False)

    valid = metrics_df.dropna(subset=['vus_pr'])
    logger.info(f"Done. {len(valid)}/{len(metrics_df)} successful.")
    if len(valid) > 0:
        logger.info(f"Mean VUS-PR: {valid['vus_pr'].mean():.4f}")
    logger.info(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()
