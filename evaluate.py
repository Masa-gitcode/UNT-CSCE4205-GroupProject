"""
Shared evaluation for every method, so all results are measured the same way.

evaluate() fits a model on the full training set, scores it once on the test
set, and reports the evidence the project requires:
    - macro-F1 (primary) and accuracy
    - confusion matrix (counts and row-normalized)
    - macro-F1 and accuracy for each test participant, plus their spread
      (mean, std, min, max) as the uncertainty estimate
    - per-class F1
    - training time (one fit) and prediction time (median of N_TIMING_REPEATS runs)
    - hardware and library versions

Everything is saved under results/:
    <name>.json        all metrics
    <name>_preds.npz   y_true, y_pred, subject  (used by error_analysis.py)
    <name>_cm.png      confusion matrix figure

Usage:
    from evaluate import evaluate
    evaluate(pipeline, X_train, y_train, X_test, y_test, subject_test, name="svm")
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import LABELS, N_TIMING_REPEATS, RESULTS_DIR

CLASS_IDS = sorted(LABELS)
CLASS_NAMES = [LABELS[c] for c in CLASS_IDS]


def _cpu_name():
    """Best-effort CPU model string on macOS, Windows or Linux."""
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _ram_gb():
    """Best-effort installed RAM in GB, or None if it cannot be read."""
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True).stdout
            return round(int(out) / 1e9, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        return None


def hardware_info():
    return {
        "cpu": _cpu_name(),
        "cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }


def per_participant(y_true, y_pred, subjects):
    """Macro-F1 and accuracy for each test participant, plus their spread.

    Macro-F1 averages over the classes present in that participant's labels
    or predictions, so a person who never did an activity is not scored 0 on
    it. (In UCI HAR every participant did all six.)
    """
    rows = []
    for s in np.unique(subjects):
        m = subjects == s
        rows.append({
            "subject": int(s),
            "n_windows": int(m.sum()),
            "macro_f1": float(f1_score(y_true[m], y_pred[m], average="macro",
                                       zero_division=0)),
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
        })
    f1s = np.array([r["macro_f1"] for r in rows])
    spread = {"mean": float(f1s.mean()), "std": float(f1s.std(ddof=1)),
              "min": float(f1s.min()), "max": float(f1s.max())}
    return rows, spread


def score(y_true, y_pred, subjects):
    """All prediction-quality metrics for one set of predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    per_class = f1_score(y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0)
    participants, spread = per_participant(y_true, y_pred, subjects)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {name: float(v) for name, v in zip(CLASS_NAMES, per_class)},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "per_participant": participants,
        "participant_macro_f1_spread": spread,
    }


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    short = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(short)):
        for j in range(len(short)):
            color = "white" if cm_norm[i, j] > 0.6 else "#222222"
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}", ha="center",
                    va="center", fontsize=7.5, color=color)
    ax.set_xticks(range(6), short)
    ax.set_yticks(range(6), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate(model, X_train, y_train, X_test, y_test, subject_test, name,
             n_repeats=N_TIMING_REPEATS, extra=None, save=True, verbose=True):
    """Fit `model` on the training set, score it once on the test set, save.

    The model is cloned first, so the caller's object is never modified and
    the timing always covers a full fit from scratch.
    """
    model = clone(model)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    # prediction time: median of several runs to reduce timing noise
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        times.append(time.perf_counter() - start)

    result = {
        "name": name,
        **score(y_test, y_pred, subject_test),
        "train_time_s": train_time,
        "predict_time_s": float(np.median(times)),
        "predict_time_runs_s": times,
        "predict_time_per_window_ms": float(np.median(times)) / len(X_test) * 1000,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "hardware": hardware_info(),
        **(extra or {}),
    }

    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        with open(RESULTS_DIR / f"{name}.json", "w") as f:
            json.dump(result, f, indent=2)
        np.savez(RESULTS_DIR / f"{name}_preds.npz",
                 y_true=y_test, y_pred=y_pred, subject=subject_test)
        plot_confusion(result["confusion_matrix"],
                       f"{name}: test macro-F1 {result['macro_f1']:.3f}",
                       RESULTS_DIR / f"{name}_cm.png")

    if verbose:
        sp = result["participant_macro_f1_spread"]
        print(f"[{name}] macro-F1 {result['macro_f1']:.4f} | accuracy {result['accuracy']:.4f} | "
              f"participants {sp['mean']:.3f} ± {sp['std']:.3f} (min {sp['min']:.3f}) | "
              f"train {train_time:.2f}s | predict {result['predict_time_s']:.3f}s")
    return result, model
