"""Local config for contamination analysis — overrides paths from root config."""

import os
import sys

# Import root config for shared settings
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# Re-export all from root config
from config import *  # noqa: E402, F403

# Override paths to point inside contamination_analysis/
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))

PROCESSED_DIR_U = os.path.join(LOCAL_DIR, 'processed_u')
RESULTS_DIR_U = os.path.join(LOCAL_DIR, 'results_u')
FIGURES_DIR_U = os.path.join(LOCAL_DIR, 'figures_u')

# TSB-AD-U data still in root datasets/
DATA_DIR_U = os.path.join(ROOT_DIR, 'datasets', 'TSB-AD-U')
TARGET_DATASETS_FILE = os.path.join(ROOT_DIR, 'target_datasets.txt')
