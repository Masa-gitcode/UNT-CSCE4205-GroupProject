"""
Error analysis across the trained methods, using the test predictions that
evaluate() saves as results/<name>_preds.npz.

Questions it answers:
    1. Which classes are hardest for each method?          (per-class F1)
    2. Which classes get confused with which?              (top confused pairs)
    3. Are errors within activity groups or across them?   (static vs dynamic)
    4. Which participants are hardest, and is it the same
       participants for every method?                      (per-participant F1)
    5. How many test windows does every method get wrong?  (shared failures)

Outputs in results/:
    error_analysis.md              tables and findings, ready for the report
    error_analysis.json            the same numbers, machine-readable
    error_participants.png         per-participant macro-F1 by method
    error_class_f1.png             per-class F1 by method
    error_confusion_matrices.png   one test confusion matrix per method

Run:  python error_analysis.py
      python error_analysis.py --methods knn=knn svm=study_svm_k561
"""

import argparse
import json
from itertools import combinations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from config import LABELS, RESULTS_DIR

CLASS_IDS = sorted(LABELS)
NAMES = [LABELS[c].title().replace("_", " ") for c in CLASS_IDS]
STATIC = {4, 5, 6}      # sitting, standing, laying
DYNAMIC = {1, 2, 3}     # walking, upstairs, downstairs

# label -> results file prefix; the first ones found are used
DEFAULT_METHODS = {
    "KNN": "knn",
    "RBF-SVM": "study_svm_k561",
    "PCA + Softmax": "softmax",
}
# fixed categorical order from the reference palette, one per method
COLORS = ["#257de0", "#f47230", "#00b894"]
INK = "#222222"


def load(methods):
    found = {}
    for label, prefix in methods.items():
        path = RESULTS_DIR / f"{prefix}_preds.npz"
        if path.exists():
            d = np.load(path)
            found[label] = {"y_true": d["y_true"], "y_pred": d["y_pred"],
                            "subject": d["subject"]}
        else:
            print(f"skipping {label}: {path.name} not found")
    if not found:
        raise SystemExit("No prediction files found in results/. Run the methods first.")
    first = next(iter(found.values()))
    for label, d in found.items():   # every method must score the same test windows
        assert np.array_equal(d["y_true"], first["y_true"]), f"{label}: different test set"
        assert np.array_equal(d["subject"], first["subject"]), f"{label}: different subjects"
    return found


def confused_pairs(y_true, y_pred, top=3):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    pairs = []
    for i, t in enumerate(CLASS_IDS):
        for j, p in enumerate(CLASS_IDS):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": NAMES[i], "predicted": NAMES[j],
                              "count": int(cm[i, j]),
                              "share_of_true_class": float(cm[i, j] / cm[i].sum())})
    return sorted(pairs, key=lambda r: -r["count"])[:top]


def error_groups(y_true, y_pred):
    wrong = y_true != y_pred
    t, p = y_true[wrong], y_pred[wrong]
    static_static = np.isin(t, list(STATIC)) & np.isin(p, list(STATIC))
    dyn_dyn = np.isin(t, list(DYNAMIC)) & np.isin(p, list(DYNAMIC))
    n = int(wrong.sum())
    return {"errors": n,
            "within_static": int(static_static.sum()),
            "within_dynamic": int(dyn_dyn.sum()),
            "across_groups": int(n - static_static.sum() - dyn_dyn.sum())}


def participant_f1(y_true, y_pred, subjects):
    # classes present for that person only, as in evaluate.per_participant
    return {int(s): float(f1_score(y_true[subjects == s], y_pred[subjects == s],
                                   average="macro", zero_division=0))
            for s in np.unique(subjects)}


def rank_corr(a, b):
    """Spearman rank correlation without scipy."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(found):
    labels = list(found)
    first = found[labels[0]]
    y_true, subjects = first["y_true"], first["subject"]
    out = {"methods": labels, "n_test": int(len(y_true))}

    out["per_class_f1"] = {
        m: dict(zip(NAMES, map(float, f1_score(y_true, d["y_pred"], labels=CLASS_IDS,
                                               average=None, zero_division=0))))
        for m, d in found.items()}
    out["confused_pairs"] = {m: confused_pairs(y_true, d["y_pred"]) for m, d in found.items()}
    out["error_groups"] = {m: error_groups(y_true, d["y_pred"]) for m, d in found.items()}

    pf = {m: participant_f1(y_true, d["y_pred"], subjects) for m, d in found.items()}
    out["participant_f1"] = pf
    out["worst_participants"] = {m: sorted(v, key=v.get)[:3] for m, v in pf.items()}
    subs = sorted(pf[labels[0]])
    out["participant_rank_correlation"] = {
        f"{a} vs {b}": rank_corr([pf[a][s] for s in subs], [pf[b][s] for s in subs])
        for a, b in combinations(labels, 2)}

    wrong_all = np.all([d["y_pred"] != y_true for d in found.values()], axis=0)
    out["shared_failures"] = {
        "count": int(wrong_all.sum()),
        "share_of_test": float(wrong_all.mean()),
        "by_true_class": {NAMES[i]: int((y_true[wrong_all] == c).sum())
                          for i, c in enumerate(CLASS_IDS)},
        "by_subject": {int(s): int((subjects[wrong_all] == s).sum())
                       for s in np.unique(subjects)},
    }
    return out


def write_markdown(out, path):
    ms = out["methods"]
    L = [f"# Error analysis ({', '.join(ms)})", "",
         f"Test set: {out['n_test']} windows from 9 unseen participants.", ""]

    L += ["## Per-class F1", "", "| Class | " + " | ".join(ms) + " |",
          "|---|" + "---|" * len(ms)]
    for n in NAMES:
        L.append(f"| {n} | " + " | ".join(f"{out['per_class_f1'][m][n]:.3f}" for m in ms) + " |")

    L += ["", "## Most confused pairs (true → predicted)", ""]
    for m in ms:
        items = "; ".join(f"{p['true']} → {p['predicted']}: {p['count']} "
                          f"({p['share_of_true_class']:.1%} of {p['true']})"
                          for p in out["confused_pairs"][m])
        L.append(f"- **{m}:** {items}")

    L += ["", "## Where errors fall", "",
          "| Method | Errors | Within static (sit/stand/lay) | Within dynamic (walk/up/down) | Across groups |",
          "|---|---|---|---|---|"]
    for m in ms:
        g = out["error_groups"][m]
        L.append(f"| {m} | {g['errors']} | {g['within_static']} | {g['within_dynamic']} | {g['across_groups']} |")

    L += ["", "## Per-participant macro-F1", "", "| Subject | " + " | ".join(ms) + " |",
          "|---|" + "---|" * len(ms)]
    for s in sorted(out["participant_f1"][ms[0]]):
        L.append(f"| {s} | " + " | ".join(f"{out['participant_f1'][m][s]:.3f}" for m in ms) + " |")
    L += [""] + [f"- Hardest 3 for {m}: subjects {out['worst_participants'][m]}" for m in ms]
    for pair, r in out["participant_rank_correlation"].items():
        L.append(f"- Rank correlation of participant difficulty, {pair}: {r:.2f}")

    sf = out["shared_failures"]
    L += ["", "## Windows every method gets wrong", "",
          f"{sf['count']} windows ({sf['share_of_test']:.1%} of the test set).", "",
          "By true class: " + ", ".join(f"{k} {v}" for k, v in sf["by_true_class"].items() if v),
          "", "By subject: " + ", ".join(f"{k}: {v}" for k, v in sf["by_subject"].items() if v)]
    path.write_text("\n".join(L) + "\n")


def plot(out):
    """Dot plots: values sit in a narrow high range, so bars would need a
    truncated baseline; dots keep the comparison honest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = out["methods"]
    off = 0.18

    def dots(categories, values_for, title, xlabel, path, ylabel):
        x = np.arange(len(categories))
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        for i, m in enumerate(ms):
            v = [values_for(m, c) for c in categories]
            ax.plot(x + (i - (len(ms) - 1) / 2) * off, v, "o", ms=8,
                    color=COLORS[i], label=m, zorder=3)
        # thin connector shows the gap between methods for each category
        for j, c in enumerate(categories):
            vs = [values_for(m, c) for m in ms]
            ax.plot([j - off * (len(ms) - 1) / 2, j + off * (len(ms) - 1) / 2],
                    [vs[0], vs[-1]], color="#cccccc", lw=1.5, zorder=2)
        ax.set_xticks(x, categories, fontsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, pad=30, fontsize=13)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=11, ncol=len(ms),
                  loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    subs = sorted(out["participant_f1"][ms[0]])
    dots([f"S{s}" for s in subs],
         lambda m, c: out["participant_f1"][m][int(c[1:])],
         "Macro-F1 for each unseen test participant", "Test participant",
         RESULTS_DIR / "error_participants.png", "Macro-F1")
    dots(NAMES, lambda m, c: out["per_class_f1"][m][c],
         "F1 for each activity class", "Activity",
         RESULTS_DIR / "error_class_f1.png", "Test F1")


def plot_confusion_grid(found, path):
    """One test confusion matrix per method, side by side (counts; colour =
    share of the true class). Boxes mark the moving group (walk, up, down)
    and the static group (sit, stand, lay): errors inside a box stay
    within their group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    short = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
    fig, axes = plt.subplots(1, len(found), figsize=(4.4 * len(found), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (m, d) in zip(axes, found.items()):
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=CLASS_IDS)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(short)):
            for j in range(len(short)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if cm_norm[i, j] > 0.6 else INK)
        for start in (0, 3):   # moving block, then static block
            ax.add_patch(Rectangle((start - 0.5, start - 0.5), 3, 3, fill=False,
                                   edgecolor=INK, lw=1.6))
        f1 = f1_score(d["y_true"], d["y_pred"], labels=CLASS_IDS, average="macro")
        ax.set_title(f"{m}: macro-F1 {f1:.3f}", fontsize=13)
        ax.set_xticks(range(len(short)), short, fontsize=11)
        ax.set_yticks(range(len(short)), short, fontsize=11)
        ax.set_xlabel("Predicted", fontsize=12)
    axes[0].set_ylabel("True", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Error analysis across methods")
    p.add_argument("--methods", nargs="*",
                   help="label=prefix pairs, e.g. KNN=knn RBF-SVM=study_svm_k561")
    a = p.parse_args()
    methods = dict(m.split("=", 1) for m in a.methods) if a.methods else DEFAULT_METHODS
    found = load(methods)
    out = analyse(found)
    with open(RESULTS_DIR / "error_analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    write_markdown(out, RESULTS_DIR / "error_analysis.md")
    plot(out)
    plot_confusion_grid(found, RESULTS_DIR / "error_confusion_matrices.png")
    print((RESULTS_DIR / "error_analysis.md").read_text())
