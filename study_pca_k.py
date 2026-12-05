"""
Focused study: how does the number of PCA components k affect the RBF-SVM's
macro-F1 and prediction time on unseen participants?

Controlled factor : k in config.K_LIST (561 = no PCA, the reference point)
Held fixed        : train/test participants, standardization, the grouped
                    5-fold CV folds, the C/gamma grid and tuning procedure,
                    the seed, and the hardware.

For every k:
    1. Grid-search C and gamma with subject-grouped CV on the training set.
       The search is re-run for each k because a gamma tuned at 561
       dimensions is mis-scaled at small k (squared distances shrink as
       components are dropped, so the same gamma gives a wider kernel).
    2. Refit the best pipeline on the full training set and score it once on
       the test set with evaluate() (macro-F1, accuracy, confusion matrix,
       per-participant F1, train and prediction time).
    3. Record the number of support vectors: SVM prediction cost is roughly
       (number of support vectors) x (k + a fixed cost per kernel evaluation),
       so at small k the support-vector count dominates.

Ablation (on by default): keep C and the numeric gamma tuned at k = 561 fixed
for every k and score them with the same CV folds. Comparing this curve with
the re-tuned curve separates the effect of dimension from the effect of a
gamma that no longer fits the data.

Outputs in results/:
    study_pca_k.csv / .json        one row per k
    study_svm_k<k>.json/_preds.npz per-k test results (from evaluate)
    study_f1_vs_k.png              macro-F1 vs k: test, CV, fixed-gamma CV
    study_cost_vs_k.png            prediction time, support vectors, train time
    study_class_f1_vs_k.png        per-class test F1 vs k
    study_cm_k10_vs_561.png        confusion matrices at k = 10 and 561

Run:  python study_pca_k.py              (full study)
      python study_pca_k.py --quick      (small grid, smoke test)
"""

import argparse
import csv
import json
import time

import numpy as np
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (K_LIST, N_FEATURES, RESULTS_DIR, SCORING, SVM_C_GRID,
                    SVM_GAMMA_GRID)
from data import load_data
from evaluate import CLASS_NAMES, evaluate
from grouped_cv import grouped_cv
from pca import PCA

# reference categorical palette (fixed order) and neutral ink
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GRAY = "#222222", "#b8b8b8"


def make_pipeline(k, C=1.0, gamma="scale"):
    """StandardScaler -> our PCA(k) -> RBF-SVM. k = 561 means no PCA."""
    steps = [("scale", StandardScaler())]
    if k < N_FEATURES:
        steps.append(("pca", PCA(n_components=k)))
    steps.append(("svc", SVC(kernel="rbf", C=C, gamma=gamma)))
    return Pipeline(steps)


def run_study(quick=False, ablation=True, n_jobs=-1):
    RESULTS_DIR.mkdir(exist_ok=True)
    X_train, y_train, subj_train, X_test, y_test, subj_test = load_data()
    if not set(subj_train).isdisjoint(subj_test):
        raise RuntimeError("train/test subjects overlap")
    folds = list(grouped_cv(X_train, y_train, subj_train))

    c_grid = [1, 10] if quick else SVM_C_GRID
    g_grid = ["scale", 1e-3] if quick else SVM_GAMMA_GRID
    k_list = [10, 561] if quick else K_LIST

    # explained variance of our PCA on the standardized training set
    full_pca = PCA().fit(StandardScaler().fit_transform(X_train))
    cum_var = np.cumsum(full_pca.all_variance_ratio_)

    # 561 first, so the ablation can reuse its tuned C and gamma
    rows, fixed = [], None
    for k in sorted(k_list, reverse=True):
        t0 = time.perf_counter()
        search = GridSearchCV(
            make_pipeline(k),
            {"svc__C": c_grid, "svc__gamma": g_grid},
            cv=folds, scoring=SCORING, n_jobs=n_jobs, refit=False,
        )
        search.fit(X_train, y_train)
        b = search.best_index_
        cv_mean = float(search.cv_results_["mean_test_score"][b])
        cv_std = float(search.cv_results_["std_test_score"][b])
        best = search.best_params_

        result, model = evaluate(
            make_pipeline(k, best["svc__C"], best["svc__gamma"]),
            X_train, y_train, X_test, y_test, subj_test,
            name=f"study_svm_k{k}", verbose=False,
        )
        svc = model.named_steps["svc"]
        row = {
            "k": k,
            "explained_variance": float(cum_var[k - 1]),
            "best_C": best["svc__C"],
            "best_gamma": best["svc__gamma"],
            "gamma_value": float(svc._gamma),   # "scale" resolved to a number
            "cv_macro_f1_mean": cv_mean,
            "cv_macro_f1_std": cv_std,
            "test_macro_f1": result["macro_f1"],
            "test_accuracy": result["accuracy"],
            "participant_f1_mean": result["participant_macro_f1_spread"]["mean"],
            "participant_f1_std": result["participant_macro_f1_spread"]["std"],
            "participant_f1_min": result["participant_macro_f1_spread"]["min"],
            "n_support_vectors": int(svc.n_support_.sum()),
            "train_time_s": result["train_time_s"],
            "predict_time_s": result["predict_time_s"],
            **{f"f1_{n}": result["per_class_f1"][n] for n in CLASS_NAMES},
        }

        if ablation:
            if fixed is None:       # k = 561 is first: store its tuned values
                fixed = {"C": best["svc__C"], "gamma": row["gamma_value"]}
            scores = cross_val_score(make_pipeline(k, fixed["C"], fixed["gamma"]),
                                     X_train, y_train, cv=folds,
                                     scoring=SCORING, n_jobs=n_jobs)
            row["cv_macro_f1_fixed_gamma_mean"] = float(scores.mean())
            row["cv_macro_f1_fixed_gamma_std"] = float(scores.std())

        rows.append(row)
        print(f"k={k:>3} | var {row['explained_variance']:.1%} | C={row['best_C']}, "
              f"gamma={row['best_gamma']} ({row['gamma_value']:.2e}) | "
              f"CV {cv_mean:.4f}±{cv_std:.4f} | test {row['test_macro_f1']:.4f} | "
              f"SV {row['n_support_vectors']} | predict {row['predict_time_s']:.3f}s"
              + (f" | fixed-gamma CV {row['cv_macro_f1_fixed_gamma_mean']:.4f}"
                 if ablation else "")
              + f" | {time.perf_counter() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: r["k"])
    with open(RESULTS_DIR / "study_pca_k.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS_DIR / "study_pca_k.json", "w") as f:
        json.dump({"fixed_from_k561": fixed, "c_grid": c_grid,
                   "gamma_grid": g_grid, "rows": rows}, f, indent=2)
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("log")


def _label_end(ax, x, y, text):
    """Direct label just right of a line's end point."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(8, 0),
                va="center", fontsize=8, color=INK)


def plot_study(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = np.array([r["k"] for r in rows])
    xt = [str(k) if k < N_FEATURES else "561\n(no PCA)" for k in ks]

    # 1. macro-F1 vs k
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    test = np.array([r["test_macro_f1"] for r in rows])
    cvm = np.array([r["cv_macro_f1_mean"] for r in rows])
    cvs = np.array([r["cv_macro_f1_std"] for r in rows])
    ax.plot(ks, test, "-o", color=BLUE, lw=2, ms=6, label="Test (C, γ re-tuned per k)")
    ax.errorbar(ks, cvm, yerr=cvs, fmt="-o", color=AQUA, lw=2, ms=6, capsize=3,
                label="CV mean ± std (re-tuned per k)")
    _label_end(ax, ks[-1], test[-1], "Test")
    _label_end(ax, ks[-1], cvm[-1] - 0.004, "CV")
    if "cv_macro_f1_fixed_gamma_mean" in rows[0]:
        fx = np.array([r["cv_macro_f1_fixed_gamma_mean"] for r in rows])
        ax.plot(ks, fx, "--o", color=ORANGE, lw=2, ms=6,
                label="CV with C, γ fixed at k = 561 values")
        _label_end(ax, ks[0], fx[0], "Fixed γ")
    _style(ax)
    ax.set_xticks(ks, xt)
    ax.minorticks_off()
    ax.set_xlabel("Number of PCA components k (log scale)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("RBF-SVM macro-F1 vs number of PCA components")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "study_f1_vs_k.png", dpi=200)
    plt.close(fig)

    # 2. cost vs k: three panels, each on its own scale (no dual axis)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, key, title, fmt in [
        (axes[0], "predict_time_s", "Prediction time (s, median of 5)", "{:.2f}"),
        (axes[1], "n_support_vectors", "Support vectors", "{:.0f}"),
        (axes[2], "train_time_s", "Training time (s)", "{:.1f}"),
    ]:
        v = np.array([r[key] for r in rows])
        ax.plot(ks, v, "-o", color=BLUE, lw=2, ms=5)
        for x, y, ha, dx in [(ks[0], v[0], "left", 4), (ks[-1], v[-1], "right", -4)]:
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                        xytext=(dx, 7), ha=ha, fontsize=8)
        ax.set_title(title, fontsize=10)
        _style(ax)
        ax.set_xticks(ks, [str(k) for k in ks], fontsize=7)
        ax.minorticks_off()
        ax.set_ylim(bottom=0, top=v.max() * 1.18)
        ax.set_xlabel("k (log scale)", fontsize=8)
    fig.suptitle("Cost of the RBF-SVM vs number of PCA components", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "study_cost_vs_k.png", dpi=200)
    plt.close(fig)

    # 3. per-class F1 vs k: hypothesis classes highlighted, others muted
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    highlight = {"SITTING": BLUE, "STANDING": ORANGE}
    other_labeled = False
    for name in CLASS_NAMES:
        v = np.array([r[f"f1_{name}"] for r in rows])
        if name in highlight:
            ax.plot(ks, v, "-o", color=highlight[name], lw=2, ms=5, zorder=3,
                    label=name.title())
            _label_end(ax, ks[-1], v[-1], name.title())
        else:
            ax.plot(ks, v, "-o", color=GRAY, lw=1.2, ms=3, zorder=2,
                    label=None if other_labeled else "Other four classes")
            other_labeled = True
    _style(ax)
    ax.set_xticks(ks, xt)
    ax.minorticks_off()
    ax.set_xlabel("Number of PCA components k (log scale)")
    ax.set_ylabel("Test F1 for the class")
    ax.set_title("Per-class F1 vs k (sitting and standing highlighted)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "study_class_f1_vs_k.png", dpi=200)
    plt.close(fig)

    # 4. confusion matrices at k = 10 and k = 561, side by side
    by_k = {r["k"]: r for r in rows}
    if 10 in by_k and N_FEATURES in by_k:
        short = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
        for ax, k in zip(axes, [10, N_FEATURES]):
            with open(RESULTS_DIR / f"study_svm_k{k}.json") as f:
                cm = np.array(json.load(f)["confusion_matrix"])
            cmn = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(6):
                for j in range(6):
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                            color="white" if cmn[i, j] > 0.6 else INK)
            ax.set_xticks(range(6), short)
            ax.set_yticks(range(6), short)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            label = "no PCA" if k == N_FEATURES else f"k = {k}"
            ax.set_title(f"{label}: test macro-F1 {by_k[k]['test_macro_f1']:.3f}",
                         fontsize=10)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "study_cm_k10_vs_561.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--quick", action="store_true", help="small grid smoke test")
    p.add_argument("--no-ablation", action="store_true", help="skip fixed-gamma ablation")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel jobs for CV")
    p.add_argument("--plots-only", action="store_true",
                   help="redraw figures from results/study_pca_k.json")
    a = p.parse_args()
    if a.plots_only:
        with open(RESULTS_DIR / "study_pca_k.json") as f:
            rows = json.load(f)["rows"]
    else:
        rows = run_study(quick=a.quick, ablation=not a.no_ablation, n_jobs=a.n_jobs)
    plot_study(rows)
    print("Saved study results and figures to", RESULTS_DIR)
