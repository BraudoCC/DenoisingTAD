#!/usr/bin/env python3
"""Main pipeline: run all modules end-to-end."""

import os
import sys
import logging
import argparse

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR


def setup_logger():
    logger = logging.getLogger('pipeline')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(h)
    return logger


def run_all(logger, skip_preprocess=False, skip_method1=False,
            skip_method2=False, skip_aggregate=False, skip_viz=False):
    """Run the full pipeline."""

    # Phase 1: Data Preprocessing
    if not skip_preprocess:
        logger.info("=" * 60)
        logger.info("Phase 1: Data Preprocessing")
        logger.info("=" * 60)
        from data_processing.preprocess import run_preprocessing
        run_preprocessing(logger)
    else:
        logger.info("Phase 1: Skipped (--skip-preprocess)")

    # Phase 2: Method 1 - iForest
    if not skip_method1:
        logger.info("=" * 60)
        logger.info("Phase 2: Method 1 — iForest Self-check")
        logger.info("=" * 60)
        from method1_iforest.iforest_check import run_all_iforest
        run_all_iforest(logger)
    else:
        logger.info("Phase 2: Skipped (--skip-method1)")

    # Phase 3: Method 2 - Similarity Matching
    if not skip_method2:
        logger.info("=" * 60)
        logger.info("Phase 3: Method 2 — Cross-sequence Similarity")
        logger.info("=" * 60)
        from method2_similarity.run_method2 import run_all_method2
        run_all_method2(logger)
    else:
        logger.info("Phase 3: Skipped (--skip-method2)")

    # Phase 4: Result Aggregation
    if not skip_aggregate:
        logger.info("=" * 60)
        logger.info("Phase 4: Result Aggregation")
        logger.info("=" * 60)
        from result_aggregation.aggregate import run_aggregation
        rows, global_stats = run_aggregation(logger)
        logger.info(f"Aggregated {len(rows)} datasets")
        logger.info(f"Train anomalies found in {global_stats['n_with_train_anomalies']} dataset(s)")
    else:
        logger.info("Phase 4: Skipped (--skip-aggregate)")

    # Phase 5: Visualization
    if not skip_viz:
        logger.info("=" * 60)
        logger.info("Phase 5: Visualization")
        logger.info("=" * 60)
        from visualization.plot_method1 import plot_method1_all
        from visualization.plot_method2 import plot_method2_all
        from visualization.plot_summary import plot_summary_all

        plot_method1_all(logger)
        plot_method2_all(logger)
        plot_summary_all(logger)
    else:
        logger.info("Phase 5: Skipped (--skip-viz)")

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info(f"Processed data: {PROCESSED_DIR}")
    logger.info(f"Results: {RESULTS_DIR}")
    logger.info(f"Figures: {FIGURES_DIR}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TSAD Training Data Contamination Study')
    parser.add_argument('--skip-preprocess', action='store_true',
                        help='Skip data preprocessing phase')
    parser.add_argument('--skip-method1', action='store_true',
                        help='Skip iForest self-check phase')
    parser.add_argument('--skip-method2', action='store_true',
                        help='Skip similarity matching phase')
    parser.add_argument('--skip-aggregate', action='store_true',
                        help='Skip result aggregation phase')
    parser.add_argument('--skip-viz', action='store_true',
                        help='Skip visualization phase')
    parser.add_argument('--phase', type=str, default=None,
                        help='Run a single phase only (1/2/3/4/5)')

    args = parser.parse_args()
    logger = setup_logger()

    if args.phase:
        args.skip_preprocess = args.phase != '1'
        args.skip_method1 = args.phase != '2'
        args.skip_method2 = args.phase != '3'
        args.skip_aggregate = args.phase != '4'
        args.skip_viz = args.phase != '5'
        logger.info(f"Running single phase: {args.phase}")

    run_all(
        logger,
        skip_preprocess=args.skip_preprocess,
        skip_method1=args.skip_method1,
        skip_method2=args.skip_method2,
        skip_aggregate=args.skip_aggregate,
        skip_viz=args.skip_viz,
    )
