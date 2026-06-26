"""Global configuration for the training data contamination study."""

import os

# --- Paths ---
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, 'datasets', 'TSB-AD-M')
PROCESSED_DIR = os.path.join(ROOT_DIR, 'processed')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
FIGURES_DIR = os.path.join(ROOT_DIR, 'figures')

# --- TSB-AD-U Univariate Experiment ---
DATA_DIR_U = os.path.join(ROOT_DIR, 'datasets', 'TSB-AD-U')
PROCESSED_DIR_U = os.path.join(ROOT_DIR, 'processed_u')
RESULTS_DIR_U = os.path.join(ROOT_DIR, 'results_u')
FIGURES_DIR_U = os.path.join(ROOT_DIR, 'figures_u')
TARGET_DATASETS_FILE = os.path.join(ROOT_DIR, 'target_datasets.txt')

# iForest: lagged features for univariate data
IFOREST_LAG_WINDOW = 30  # sliding window size to create features for iForest

# --- Dataset Selection: first dataset (_id_1_) from each family ---
# (filename_pattern, family_name)
DATASET_FILES = [
    '001_Genesis_id_1_Sensor_tr_4055_1st_15538.csv',
    '002_MSL_id_1_Sensor_tr_500_1st_900.csv',
    '018_Daphnet_id_1_HumanActivity_tr_9693_1st_20732.csv',
    '019_MITDB_id_1_Medical_tr_37500_1st_103211.csv',
    '032_GHL_id_1_Sensor_tr_50000_1st_65001.csv',
    '057_SMD_id_1_Facility_tr_4529_1st_4629.csv',
    '079_LTDB_id_1_Medical_tr_3618_1st_3718.csv',
    '084_SVDB_id_1_Medical_tr_12973_1st_13073.csv',
    '115_PSM_id_1_Facility_tr_50000_1st_129872.csv',
    '116_TAO_id_1_Environment_tr_500_1st_3.csv',
    '129_OPPORTUNITY_id_1_HumanActivity_tr_1801_1st_1901.csv',
    '137_CreditCard_id_1_Finance_tr_500_1st_541.csv',
    '138_CATSv2_id_1_Sensor_tr_16568_1st_16668.csv',
    '144_SMAP_id_1_Sensor_tr_2052_1st_5300.csv',
    '171_SWaT_id_1_Sensor_tr_3749_1st_9522.csv',
    '173_GECCO_id_1_Sensor_tr_16165_1st_16265.csv',
    '174_Exathlon_id_1_Facility_tr_10766_1st_12590.csv',
]

# --- Method 1: iForest ---
IFOREST_CONTAMINATION = 'auto'
IFOREST_RANDOM_STATE = 42
IFOREST_TOP_K = 10  # number of top anomalous segments to extract

# --- Method 2: Similarity Matching ---
SEGMENT_MIN_LENGTH = 3       # >= 3 consecutive Label=1 → segment anomaly
POINT_MAX_LENGTH = 2         # <= 2 consecutive Label=1 → point anomaly
POINT_CONTEXT_WINDOW = 15    # context window radius for point anomaly spike score
TOP_M_DIMS = 5               # max number of top-contributing dimensions to use
MATCH_TOP_K = 3              # top-K matches per test anomaly
SLIDING_WINDOW_STRIDE = 1    # stride for sliding window on training set

# --- Visualization ---
FIGSIZE_OVERVIEW = (20, 12)
FIGSIZE_DETAIL = (16, 10)
FIGSIZE_MATCH = (20, 8)
DEFAULT_WINDOW_RADIUS = 100  # fallback window radius when segment_len_mean unavailable
