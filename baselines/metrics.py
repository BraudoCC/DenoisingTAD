"""Thin wrapper: delegates VUS-PR computation to the canonical metrics.py at project root."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import vus_auc


def compute_vus_pr(labels, score, sliding_window=100):
    """Compute VUS-PR using the canonical implementation from metrics.py."""
    _, vus_pr = vus_auc(labels, score, sliding_window=sliding_window)
    return vus_pr
