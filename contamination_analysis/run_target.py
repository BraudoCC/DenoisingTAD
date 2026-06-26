#!/usr/bin/env python3
"""Pipeline: TSB-AD-U univariate target dataset contamination check."""

import os
import sys
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PROCESSED_DIR_U, RESULTS_DIR_U, FIGURES_DIR_U


def setup_logger():
    logger = logging.getLogger('target_pipeline')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
    return logger


def run_all(logger, skip_preprocess=False, skip_method1=False,
            skip_method2=False, skip_aggregate=False, skip_viz=False):

    if not skip_preprocess:
        logger.info("=" * 60)
        logger.info("Phase 1: Preprocessing (lagged features)")
        logger.info("=" * 60)
        from experiment_univariate.preprocess import run_preprocessing
        run_preprocessing(logger)

    if not skip_method1:
        logger.info("=" * 60)
        logger.info("Phase 2: iForest Self-check")
        logger.info("=" * 60)
        from experiment_univariate.iforest_check import run_all_iforest
        run_all_iforest(logger)

    if not skip_method2:
        logger.info("=" * 60)
        logger.info("Phase 3: Similarity Matching (1D)")
        logger.info("=" * 60)
        from experiment_univariate.similarity_match import run_all_method2
        run_all_method2(logger)

    if not skip_aggregate:
        logger.info("=" * 60)
        logger.info("Phase 4: Aggregation")
        logger.info("=" * 60)
        from experiment_univariate.aggregate import run_aggregation
        run_aggregation(logger)

    if not skip_viz:
        logger.info("=" * 60)
        logger.info("Phase 5: Visualization")
        logger.info("=" * 60)
        from experiment_univariate.visualization import plot_all
        plot_all(logger)

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info(f"Data: {PROCESSED_DIR_U}")
    logger.info(f"Results: {RESULTS_DIR_U}")
    logger.info(f"Figures: {FIGURES_DIR_U}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TSB-AD-U Target Dataset Contamination Study')
    parser.add_argument('--skip-preprocess', action='store_true')
    parser.add_argument('--skip-method1', action='store_true')
    parser.add_argument('--skip-method2', action='store_true')
    parser.add_argument('--skip-aggregate', action='store_true')
    parser.add_argument('--skip-viz', action='store_true')
    parser.add_argument('--phase', type=str, default=None, help='Run single phase (1-5)')

    args = parser.parse_args()
    logger = setup_logger()

    if args.phase:
        args.skip_preprocess = args.phase != '1'
        args.skip_method1 = args.phase != '2'
        args.skip_method2 = args.phase != '3'
        args.skip_aggregate = args.phase != '4'
        args.skip_viz = args.phase != '5'
        logger.info(f"Single phase: {args.phase}")

    run_all(logger,
            skip_preprocess=args.skip_preprocess,
            skip_method1=args.skip_method1,
            skip_method2=args.skip_method2,
            skip_aggregate=args.skip_aggregate,
            skip_viz=args.skip_viz)
