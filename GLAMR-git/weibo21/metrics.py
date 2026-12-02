# -*- coding: utf-8 -*-
"""与 goosipcop2 一致的二分类指标：0=Real，1=Fake。"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


METRIC_NAMES = (
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Fake Precision",
    "Fake Recall",
    "Fake F1",
    "Real Precision",
    "Real Recall",
    "Real F1",
)


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, float]:
    true = np.asarray(list(y_true), dtype=np.int64)
    pred = np.asarray(list(y_pred), dtype=np.int64)
    return {
        "Accuracy": float(accuracy_score(true, pred)),
        "Macro Precision": float(precision_score(true, pred, average="macro", zero_division=0)),
        "Macro Recall": float(recall_score(true, pred, average="macro", zero_division=0)),
        "Macro F1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "Fake Precision": float(precision_score(true, pred, pos_label=1, average="binary", zero_division=0)),
        "Fake Recall": float(recall_score(true, pred, pos_label=1, average="binary", zero_division=0)),
        "Fake F1": float(f1_score(true, pred, pos_label=1, average="binary", zero_division=0)),
        "Real Precision": float(precision_score(true, pred, pos_label=0, average="binary", zero_division=0)),
        "Real Recall": float(recall_score(true, pred, pos_label=0, average="binary", zero_division=0)),
        "Real F1": float(f1_score(true, pred, pos_label=0, average="binary", zero_division=0)),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    return " | ".join(f"{name}={metrics[name]:.4f}" for name in METRIC_NAMES)


def is_better(candidate: dict[str, float], best: dict[str, float] | None) -> bool:
    if best is None:
        return True
    if candidate["Macro F1"] != best["Macro F1"]:
        return candidate["Macro F1"] > best["Macro F1"]
    return candidate["Accuracy"] > best["Accuracy"]

