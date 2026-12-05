"""
Method 3: our own PCA + softmax regression, trained with mini-batch SGD.

Model (6 classes, k PCA features per window)
    scores         S = Z W + b                 Z: n x k, W: k x 6, b: 6
    probabilities  P = softmax(S), row by row  (scores shifted by the row
                                               maximum first, for stability)
    objective      L = mean cross-entropy + (lambda / 2) * ||W||^2
                   (the bias b is not penalized)

Gradient (derived by hand, checked against finite differences below)
    dL/dS = (P - Y) / n                        Y: one-hot labels
    dL/dW = Z^T (P - Y) / n + lambda * W
    dL/db = column sums of (P - Y) / n

Training
    Mini-batch SGD with a constant step size. Every epoch shuffles the
    training rows (seeded with config.SEED), cuts them into batches of
    config.BATCH_SIZE rows and takes one step per batch, for config.EPOCHS
    epochs. Weights start at zero; the objective is convex, so the start
    point does not change the optimum.

Pipeline
    StandardScaler -> our PCA(k) -> rescale each component to unit variance
    -> SoftmaxRegression. The rescaling matters for SGD: on standardized HAR
    features the first principal component has about 540 times the variance
    of the 100th, so one step size would overshoot along the first component
    and barely move along the last. With unit-variance inputs the curvature
    of the objective is at most about 1/2 in every direction. Scaling, PCA and
    the rescaling are refit inside every CV fold, as for the SVM.

Selection
    k, the step size and lambda are chosen together by subject-grouped
    5-fold CV on macro-F1 (grids in config.py). The selected pipeline is
    refit on the full training set and scored once on the test set with
    evaluate(), exactly like KNN and the SVM.

Verification
    1. The analytic gradient matches a central finite-difference gradient.
    2. The optimizer reaches the right answer: on the selected PCA features
       with lambda = 0.01, our SGD (step size 0.01, run for 500 epochs so it
       can converge) ends close to the optimal objective that scikit-learn's
       LBFGS solver finds for the same loss, and the two predict the same
       label on almost every test window.
       (scikit-learn is used only as a reference here.)

Outputs in results/:
    softmax.json / _preds.npz / _cm.png   test results (from evaluate)
    softmax_cv.csv                        CV score of every grid point
    softmax_verification.json             gradient check and solver check
    softmax_loss_curve.png                SGD objective per epoch vs LBFGS

Run:  python softmax.py            (tune, score on test, verify)
      python softmax.py --quick    (small grid and few epochs, smoke test)
"""

import argparse
import csv
import json
import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (BATCH_SIZE, EPOCHS, N_TEST_ROWS, N_TRAIN_ROWS, RESULTS_DIR,
                    SCORING, SEED, SOFTMAX_L2_GRID, SOFTMAX_LR_GRID,
                    SOFTMAX_PCA_K_GRID)
from data import load_data
from evaluate import evaluate
from grouped_cv import grouped_cv
from pca import PCA

BLUE, INK = "#257de0", "#222222"


class SoftmaxRegression(BaseEstimator, ClassifierMixin):
    """Multinomial logistic (softmax) regression trained with mini-batch SGD.

    Parameters
    ----------
    lr : float            step size of every SGD update
    l2 : float            lambda in  mean cross-entropy + lambda/2 * ||W||^2
    batch_size : int      rows per mini-batch
    epochs : int          full passes over the training data
    random_state : int    seed for the batch shuffling
    """

    def __init__(self, lr=0.1, l2=1e-4, batch_size=BATCH_SIZE, epochs=EPOCHS,
                 random_state=SEED):
        self.lr = lr
        self.l2 = l2
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

    # -- model -------------------------------------------------------------
    @staticmethod
    def _log_softmax(S):
        S = S - S.max(axis=1, keepdims=True)
        return S - np.log(np.exp(S).sum(axis=1, keepdims=True))

    def _one_hot(self, y):
        return (np.asarray(y)[:, None] == self.classes_[None, :]).astype(float)

    def objective(self, Z, y):
        """Mean cross-entropy plus lambda/2 * ||W||^2 at the current weights."""
        log_p = self._log_softmax(Z @ self.W_ + self.b_)
        ce = -np.mean(np.sum(self._one_hot(y) * log_p, axis=1))
        return float(ce + 0.5 * self.l2 * np.sum(self.W_ ** 2))

    def gradients(self, Z, Y):
        """Gradient of the objective on rows Z with one-hot labels Y."""
        P = np.exp(self._log_softmax(Z @ self.W_ + self.b_))
        G = (P - Y) / len(Z)
        return Z.T @ G + self.l2 * self.W_, G.sum(axis=0)

    # -- scikit-learn API --------------------------------------------------
    def fit(self, X, y):
        Z = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, k = Z.shape
        Y = self._one_hot(y)
        self.W_ = np.zeros((k, len(self.classes_)))
        self.b_ = np.zeros(len(self.classes_))
        self.n_features_in_ = k

        rng = np.random.default_rng(self.random_state)
        self.loss_curve_ = [self.objective(Z, y)]
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                rows = order[start:start + self.batch_size]
                gW, gb = self.gradients(Z[rows], Y[rows])
                self.W_ -= self.lr * gW
                self.b_ -= self.lr * gb
            self.loss_curve_.append(self.objective(Z, y))
            if not np.isfinite(self.loss_curve_[-1]):
                raise FloatingPointError(f"SGD diverged with lr={self.lr}")
        return self

    def predict_proba(self, X):
        return np.exp(self._log_softmax(np.asarray(X, dtype=float) @ self.W_ + self.b_))

    def predict(self, X):
        S = np.asarray(X, dtype=float) @ self.W_ + self.b_
        return self.classes_[np.argmax(S, axis=1)]


def make_pipeline(k, lr=0.1, l2=1e-4, epochs=EPOCHS):
    """StandardScaler -> our PCA(k) -> unit-variance rescaling -> softmax."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=k)),
        ("rescale", StandardScaler()),
        ("softmax", SoftmaxRegression(lr=lr, l2=l2, epochs=epochs)),
    ])


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def gradient_check(n=40, k=6, c=4, l2=1e-2, eps=1e-6, seed=0):
    """Compare the analytic gradient with central finite differences."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, k))
    y = rng.permutation(np.arange(n) % c)
    m = SoftmaxRegression(l2=l2)
    m.classes_ = np.arange(c)
    m.W_ = rng.normal(scale=0.5, size=(k, c))
    m.b_ = rng.normal(scale=0.5, size=c)
    gW, gb = m.gradients(Z, m._one_hot(y))

    def numeric(param):
        g = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            up = m.objective(Z, y)
            param[idx] = old - eps
            down = m.objective(Z, y)
            param[idx] = old
            g[idx] = (up - down) / (2 * eps)
        return g

    nW, nb = numeric(m.W_), numeric(m.b_)
    a, b = np.concatenate([gW.ravel(), gb]), np.concatenate([nW.ravel(), nb])
    return {"max_abs_diff": float(np.max(np.abs(a - b))),
            "relative_error": float(np.linalg.norm(a - b) / np.linalg.norm(a + b))}


def solver_check(pipe, X_train, y_train, X_test, l2=0.01, lr=0.01, epochs=500):
    """Train our SGD and scikit-learn's LBFGS solver on the same objective
    and the same features; compare objective values and test predictions."""
    from sklearn.linear_model import LogisticRegression

    feats = Pipeline(pipe.steps[:-1])          # fitted scale -> PCA -> rescale
    Z_train, Z_test = feats.transform(X_train), feats.transform(X_test)
    sel = pipe.named_steps["softmax"]
    ours = SoftmaxRegression(lr=lr, l2=l2, batch_size=sel.batch_size,
                             epochs=epochs).fit(Z_train, y_train)

    # sklearn minimizes 1/2 ||W||^2 + C * sum(cross-entropy); dividing ours
    # by lambda * n gives the same function when C = 1 / (lambda * n)
    ref = LogisticRegression(C=1.0 / (ours.l2 * len(Z_train)), tol=1e-10,
                             max_iter=10000).fit(Z_train, y_train)
    best = SoftmaxRegression(l2=ours.l2)
    best.classes_ = ref.classes_
    best.W_, best.b_ = ref.coef_.T.copy(), ref.intercept_.copy()

    obj_sgd, obj_ref = ours.objective(Z_train, y_train), best.objective(Z_train, y_train)
    return {
        "l2": l2,
        "lr": lr,
        "epochs": epochs,
        "objective_sgd": obj_sgd,
        "objective_lbfgs": obj_ref,
        "relative_gap": (obj_sgd - obj_ref) / obj_ref,
        "test_prediction_agreement": float(np.mean(ours.predict(Z_test) == best.predict(Z_test))),
        "loss_curve": ours.loss_curve_,
    }


def plot_loss_curve(curve, optimum, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(range(len(curve)), curve, "-", color=BLUE, lw=2)
    ax.axhline(optimum, color=INK, lw=1, ls="--")
    ax.annotate("LBFGS optimum", (len(curve) - 1, optimum), textcoords="offset points",
                xytext=(0, 6), ha="right", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training objective (log scale)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tune, score on test, verify
# ---------------------------------------------------------------------------
def run(quick=False, n_jobs=-1):
    RESULTS_DIR.mkdir(exist_ok=True)
    X_train, y_train, subj_train, X_test, y_test, subj_test = load_data()
    if (len(X_train), len(X_test)) != (N_TRAIN_ROWS, N_TEST_ROWS):
        raise RuntimeError("unexpected train/test sizes; check the data folder")
    if not set(subj_train).isdisjoint(subj_test):
        raise RuntimeError("train/test subjects overlap")
    folds = list(grouped_cv(X_train, y_train, subj_train))

    grid = {"pca__n_components": [20, 50] if quick else SOFTMAX_PCA_K_GRID,
            "softmax__lr": [0.1] if quick else SOFTMAX_LR_GRID,
            "softmax__l2": [1e-4] if quick else SOFTMAX_L2_GRID}
    epochs = 5 if quick else EPOCHS

    t0 = time.perf_counter()
    search = GridSearchCV(make_pipeline(grid["pca__n_components"][0], epochs=epochs),
                          grid, cv=folds, scoring=SCORING, n_jobs=n_jobs, refit=False)
    search.fit(X_train, y_train)
    cvr = search.cv_results_
    rows = [{"k": p["pca__n_components"], "lr": p["softmax__lr"], "l2": p["softmax__l2"],
             "cv_macro_f1_mean": float(m), "cv_macro_f1_std": float(s)}
            for p, m, s in zip(cvr["params"], cvr["mean_test_score"], cvr["std_test_score"])]
    with open(RESULTS_DIR / "softmax_cv.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    b = search.best_index_
    best = rows[b]
    fold_scores = [float(cvr[f"split{i}_test_score"][b]) for i in range(len(folds))]
    print(f"CV: best k={best['k']}, lr={best['lr']}, l2={best['l2']} | "
          f"{best['cv_macro_f1_mean']:.4f} ± {best['cv_macro_f1_std']:.4f} | "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    result, model = evaluate(
        make_pipeline(best["k"], best["lr"], best["l2"], epochs=epochs),
        X_train, y_train, X_test, y_test, subj_test, name="softmax",
        extra={"selected": {"k": best["k"], "lr": best["lr"], "l2": best["l2"],
                            "batch_size": BATCH_SIZE, "epochs": epochs, "seed": SEED},
               "cv_macro_f1_mean": best["cv_macro_f1_mean"],
               "cv_macro_f1_std": best["cv_macro_f1_std"],
               "cv_fold_scores": fold_scores,
               "grid": grid})

    verification = {"gradient_check": gradient_check(),
                    "solver_check": solver_check(model, X_train, y_train, X_test)}
    with open(RESULTS_DIR / "softmax_verification.json", "w") as f:
        json.dump(verification, f, indent=2)
    g, lb = verification["gradient_check"], verification["solver_check"]
    print(f"gradient check: relative error {g['relative_error']:.1e} | "
          f"SGD objective {lb['objective_sgd']:.5f} vs LBFGS {lb['objective_lbfgs']:.5f} "
          f"({lb['relative_gap']:.2%} above) | same test prediction on "
          f"{lb['test_prediction_agreement']:.2%} of windows")

    plot_loss_curve(lb["loss_curve"], lb["objective_lbfgs"],
                    f"Our SGD vs the LBFGS optimum (k = {best['k']}, "
                    f"lr = {lb['lr']:g}, λ = {lb['l2']:g}, {lb['epochs']} epochs)",
                    RESULTS_DIR / "softmax_loss_curve.png")
    return result, verification


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Own PCA + softmax regression")
    p.add_argument("--quick", action="store_true", help="small grid, 5 epochs")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()
    run(quick=a.quick, n_jobs=a.n_jobs)
