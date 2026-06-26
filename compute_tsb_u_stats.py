"""
Compute comprehensive statistics for all TSB-AD-U datasets.

Output: tsb_ad_u_statistics.csv with per-dataset train/test/anomaly statistics.
"""

import os
import numpy as np
import pandas as pd
from config import ROOT_DIR

DATA_DIR = os.path.join(ROOT_DIR, 'datasets', 'TSB-AD-U')
OUTPUT_CSV = os.path.join(ROOT_DIR, 'tsb_ad_u_statistics.csv')

# Column order for output CSV
COLUMNS = [
    'dataset_id',
    # Sample counts
    'train_samples', 'test_samples',
    'train_anomalies', 'train_anomaly_ratio', 'test_anomaly_ratio',
    # Train statistics
    'train_mean', 'train_std', 'train_min',
    'train_p001', 'train_p01', 'train_p25', 'train_p50', 'train_p75',
    'train_p99', 'train_p999', 'train_max',
    # Test statistics
    'test_mean', 'test_std', 'test_min',
    'test_p001', 'test_p01', 'test_p25', 'test_p50', 'test_p75',
    'test_p90', 'test_p999', 'test_max',
    # Test anomaly statistics (stats of test data points where Label==1)
    'test_anomaly_mean', 'test_anomaly_std', 'test_anomaly_min',
    'test_anomaly_p01', 'test_anomaly_p25', 'test_anomaly_p50',
    'test_anomaly_p75', 'test_anomaly_p99', 'test_anomaly_max',
]


def percentile_values(arr, percentiles):
    """Compute percentile values; returns list of floats, NaN for empty."""
    if len(arr) == 0:
        return [np.nan] * len(percentiles)
    return list(np.percentile(arr, percentiles))


def compute_dataset_stats(filepath, filename):
    """Compute all statistics for a single dataset."""
    df = pd.read_csv(filepath)
    data = df.iloc[:, 0].to_numpy(dtype=np.float64)
    labels = df.iloc[:, -1].to_numpy(dtype=np.float64)

    # Parse train_end from filename
    parts = filename.split('_')
    train_end = None
    for i, part in enumerate(parts):
        if part == 'tr':
            train_end = int(parts[i + 1])
            break

    if train_end is None:
        raise ValueError(f"Cannot parse train_end from filename: {filename}")

    # Split
    train_data = data[:train_end]
    train_labels = labels[:train_end]
    test_data = data[train_end:]
    test_labels = labels[train_end:]

    # --- Sample counts ---
    train_samples = len(train_data)
    test_samples = len(test_data)
    train_anomalies = int((train_labels != 0).sum())
    train_anomaly_ratio = train_anomalies / train_samples if train_samples > 0 else np.nan
    test_anomaly_count = int((test_labels == 1).sum())
    test_anomaly_ratio = test_anomaly_count / test_samples if test_samples > 0 else np.nan

    # --- Train percentiles ---
    train_perc = percentile_values(
        train_data,
        [0.1, 1, 25, 50, 75, 99, 99.9]  # p001, p01, p25, p50, p75, p99, p999
    )

    # --- Test percentiles ---
    test_perc = percentile_values(
        test_data,
        [0.1, 1, 25, 50, 75, 90, 99.9]  # p001, p01, p25, p50, p75, p90, p999
    )

    # --- Test anomaly subset ---
    test_anomaly_data = test_data[test_labels == 1]

    # --- Build row ---
    row = {
        'dataset_id': filename.replace('.csv', ''),
        'train_samples': train_samples,
        'test_samples': test_samples,
        'train_anomalies': train_anomalies,
        'train_anomaly_ratio': round(train_anomaly_ratio, 8) if not np.isnan(train_anomaly_ratio) else np.nan,
        'test_anomaly_ratio': round(test_anomaly_ratio, 8),

        'train_mean': float(np.mean(train_data)),
        'train_std': float(np.std(train_data)),
        'train_min': float(np.min(train_data)),
        'train_p001': round(train_perc[0], 6),
        'train_p01': round(train_perc[1], 6),
        'train_p25': round(train_perc[2], 6),
        'train_p50': round(train_perc[3], 6),
        'train_p75': round(train_perc[4], 6),
        'train_p99': round(train_perc[5], 6),
        'train_p999': round(train_perc[6], 6),
        'train_max': float(np.max(train_data)),

        'test_mean': float(np.mean(test_data)),
        'test_std': float(np.std(test_data)),
        'test_min': float(np.min(test_data)),
        'test_p001': round(test_perc[0], 6),
        'test_p01': round(test_perc[1], 6),
        'test_p25': round(test_perc[2], 6),
        'test_p50': round(test_perc[3], 6),
        'test_p75': round(test_perc[4], 6),
        'test_p90': round(test_perc[5], 6),
        'test_p999': round(test_perc[6], 6),
        'test_max': float(np.max(test_data)),
    }

    # Test anomaly statistics
    if len(test_anomaly_data) > 0:
        anom_perc = percentile_values(test_anomaly_data, [1, 25, 50, 75, 99])
        row.update({
            'test_anomaly_mean': float(np.mean(test_anomaly_data)),
            'test_anomaly_std': float(np.std(test_anomaly_data)),
            'test_anomaly_min': float(np.min(test_anomaly_data)),
            'test_anomaly_p01': round(anom_perc[0], 6),
            'test_anomaly_p25': round(anom_perc[1], 6),
            'test_anomaly_p50': round(anom_perc[2], 6),
            'test_anomaly_p75': round(anom_perc[3], 6),
            'test_anomaly_p99': round(anom_perc[4], 6),
            'test_anomaly_max': float(np.max(test_anomaly_data)),
        })
    else:
        row.update({
            'test_anomaly_mean': np.nan,
            'test_anomaly_std': np.nan,
            'test_anomaly_min': np.nan,
            'test_anomaly_p01': np.nan,
            'test_anomaly_p25': np.nan,
            'test_anomaly_p50': np.nan,
            'test_anomaly_p75': np.nan,
            'test_anomaly_p99': np.nan,
            'test_anomaly_max': np.nan,
        })

    return row


def main():
    files = sorted(os.listdir(DATA_DIR))
    print(f"Processing {len(files)} files from {DATA_DIR}")

    rows = []
    errors = []

    for i, filename in enumerate(files):
        filepath = os.path.join(DATA_DIR, filename)
        try:
            row = compute_dataset_stats(filepath, filename)
            rows.append(row)
        except Exception as e:
            errors.append((filename, str(e)))

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(files)}")

    print(f"Completed: {len(rows)} succeeded, {len(errors)} errors")

    if errors:
        print("Errors:")
        for fname, err in errors[:10]:
            print(f"  {fname}: {err}")

    # Write CSV
    df_out = pd.DataFrame(rows, columns=COLUMNS)
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"Output written to {OUTPUT_CSV}")
    print(f"Rows: {len(df_out)}, Columns: {len(df_out.columns)}")

    # Quick summary
    n_train_anom = (df_out['train_anomalies'] > 0).sum()
    n_test_anom = (df_out['test_anomaly_ratio'] > 0).sum()
    print(f"\nSummary:")
    print(f"  Datasets with train anomalies: {n_train_anom}/{len(df_out)}")
    print(f"  Datasets with test anomalies:  {n_test_anom}/{len(df_out)}")


if __name__ == '__main__':
    main()
