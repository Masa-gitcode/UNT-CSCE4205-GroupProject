"""
Robustness checks behind the claims made about the focused study.

Run after study_pca_k.py. Nothing here touches the test set for any choice:
it reuses the C and gamma that grouped CV already selected at each k.

1. Paired CV comparison. Every k is scored on the same 5 folds, so the fair
   question is how much k differs from k = 561 *within* each fold. The spread
   of the fold means (about +/-0.045) mixes in how hard each fold's people
   are, which is the same for every k.
2. Paired test comparison: per-participant macro-F1 at k vs k = 561 for the
   9 test people.
3. Per-class F1 change vs k = 561: which activities degrade first.
4. Support vectors with C and gamma held at their k = 561 values, to check
   that the growth at small k comes from class overlap, not from the
   different C chosen at each k. Prediction time for the same models
   (median of N_TIMING_REPEATS runs, this machine).
5. KNN's grouped-CV macro-F1 over a wide range of neighbours, to check that
   the reported k = 11 is not under-tuned.

Output: results/robustness.json, plus a printed summary.
Run:    python robustness_checks.py   (about 3 minutes on a laptop CPU)
"""

import json
import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score

from baselines import knn_model
from config import N_FEATURES, N_TIMING_REPEATS, RESULTS_DIR, SCORING
from data import load_data
from evaluate import CLASS_NAMES, hardware_info
from grouped_cv import grouped_cv
from study_pca_k import make_pipeline

KNN_CURVE = [1, 3, 5, 7, 9, 11, 15, 21, 25, 31, 41, 51, 75, 101]


def participant_f1(path):
    d = np.load(path)
    return np.array([f1_score(d["y_true"][d["subject"] == s], d["y_pred"][d["subject"] == s],
                              average="macro")
                     for s in np.unique(d["subject"])])


def summary(diff_points):
    d = np.asarray(diff_points)
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "n_lower": int((d < 0).sum()), "n": int(d.size),
            "values": [round(float(v), 3) for v in d]}


def main():
    X, y, subjects, X_test, _, _ = load_data()
    folds = list(grouped_cv(X, y, subjects))
    with open(RESULTS_DIR / "study_pca_k.json") as f:
        study = json.load(f)
    rows = {r["k"]: r for r in study["rows"]}
    ref = rows[N_FEATURES]
    out = {}

    # 1. paired CV
    fold_scores = {k: cross_val_score(make_pipeline(k, r["best_C"], r["best_gamma"]),
                                      X, y, cv=folds, scoring=SCORING, n_jobs=-1)
                   for k, r in rows.items()}
    out["cv_fold_scores"] = {k: [round(float(v), 4) for v in s] for k, s in fold_scores.items()}
    out["paired_cv_vs_561_points"] = {
        k: summary((fold_scores[k] - fold_scores[N_FEATURES]) * 100)
        for k in rows if k != N_FEATURES}

    # 2. paired test, per participant
    base = participant_f1(RESULTS_DIR / f"study_svm_k{N_FEATURES}_preds.npz")
    out["paired_test_participants_vs_561_points"] = {
        k: summary((participant_f1(RESULTS_DIR / f"study_svm_k{k}_preds.npz") - base) * 100)
        for k in rows if k != N_FEATURES}

    # 3. per-class change
    out["per_class_f1_change_vs_561_points"] = {
        k: {n: round((rows[k][f"f1_{n}"] - ref[f"f1_{n}"]) * 100, 2) for n in CLASS_NAMES}
        for k in rows if k != N_FEATURES}
    out["weakest_class_per_k"] = {
        k: min(CLASS_NAMES, key=lambda n: rows[k][f"f1_{n}"]) for k in rows}

    # 4. support vectors and prediction time with C, gamma held fixed
    fixed = study["fixed_from_k561"]
    held = {}
    for k in sorted(rows, reverse=True):
        model = make_pipeline(k, fixed["C"], fixed["gamma"]).fit(X, y)
        times = []
        for _ in range(N_TIMING_REPEATS):
            start = time.perf_counter()
            model.predict(X_test)
            times.append(time.perf_counter() - start)
        held[k] = {"n_support_vectors": int(model.named_steps["svc"].n_support_.sum()),
                   "predict_time_s": float(np.median(times))}
    out["fixed_C_gamma"] = {"C": fixed["C"], "gamma": fixed["gamma"], "by_k": held}

    # 5. KNN neighbours curve
    out["knn_cv_macro_f1"] = {
        kk: float(cross_val_score(knn_model(kk), X, y, cv=folds, scoring=SCORING,
                                  n_jobs=-1).mean())
        for kk in KNN_CURVE}
    out["hardware"] = hardware_info()

    with open(RESULTS_DIR / "robustness.json", "w") as f:
        json.dump(out, f, indent=2)

    # printed summary
    print("Paired CV, k vs no PCA (macro-F1 points, mean ± sd over 5 folds, folds lower):")
    for k, s in sorted(out["paired_cv_vs_561_points"].items()):
        print(f"  k={k:>3}: {s['mean']:+.2f} ± {s['sd']:.2f}  ({s['n_lower']}/{s['n']} folds lower)")
    print("Paired test, k vs no PCA (points, mean ± sd over 9 people, people lower):")
    for k, s in sorted(out["paired_test_participants_vs_561_points"].items()):
        print(f"  k={k:>3}: {s['mean']:+.2f} ± {s['sd']:.2f}  ({s['n_lower']}/{s['n']} people lower)")
    print("Weakest class per k:", out["weakest_class_per_k"])
    print(f"Support vectors / prediction time with C={fixed['C']}, gamma={fixed['gamma']} fixed:")
    for k, h in sorted(held.items()):
        print(f"  k={k:>3}: {h['n_support_vectors']} SV, {h['predict_time_s']:.3f} s")
    best = max(out["knn_cv_macro_f1"], key=out["knn_cv_macro_f1"].get)
    print("KNN CV macro-F1:", {k: round(v, 4) for k, v in out["knn_cv_macro_f1"].items()},
          "best k:", best)


if __name__ == "__main__":
    main()
