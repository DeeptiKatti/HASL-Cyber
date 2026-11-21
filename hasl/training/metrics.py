"""
hasl/training/metrics.py

Multi-label validation metrics (all MEASURED on the real val subset):
  * micro-F1: F1 over all (image, class) decisions at threshold 0.5
  * macro-F1: mean of per-class F1, over classes that have >= 1 positive in the evaluated images
  * mAP:      mean over those classes of average precision (area under precision-recall, sklearn)
Classes with no positive image cannot have a meaningful AP/F1 and are listed as excluded.
"""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def multilabel_metrics(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    present = [c for c in range(y_true.shape[1]) if y_true[:, c].sum() > 0]
    ap = {c: float(average_precision_score(y_true[:, c], y_score[:, c])) for c in present}
    f1c = {c: float(f1_score(y_true[:, c], y_pred[:, c], zero_division=0)) for c in present}
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(np.mean(list(f1c.values()))) if present else float("nan"),
        "mAP": float(np.mean(list(ap.values()))) if present else float("nan"),
        "ap": ap,
        "excluded": [c for c in range(y_true.shape[1]) if c not in present],
    }
