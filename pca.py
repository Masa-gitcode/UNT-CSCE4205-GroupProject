"""
Principal component analysis written from scratch with NumPy.

Steps (fit):
    1. Learn the mean of each feature on the TRAINING data and center it.
    2. Compute the covariance matrix  C = Xc^T Xc / (n - 1)      (d x d).
    3. Eigendecompose C with np.linalg.eigh (C is symmetric, so eigh is the
       right tool: real eigenvalues, orthonormal eigenvectors).
    4. Sort eigenvalues from largest to smallest; the eigenvectors in that
       order are the principal directions.
    5. Keep the top k as `components_` (k x d).

transform:          Z = (X - mean_) @ components_.T        (n x k)
inverse_transform:  X_hat = Z @ components_ + mean_        (n x d)

The mean and the components are learned parameters. They are fit on the
training data only and reused unchanged on validation and test data, so the
transform never sees statistics from held-out participants.

The class follows the scikit-learn estimator API (fit / transform), so it
drops into a Pipeline and is refit inside every cross-validation fold.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PCA(BaseEstimator, TransformerMixin):
    """PCA via eigendecomposition of the covariance matrix.

    Parameters
    ----------
    n_components : int or None
        Number of components k to keep. None keeps all d.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        k = d if self.n_components is None else int(self.n_components)
        if not 1 <= k <= d:
            raise ValueError(f"n_components must be in [1, {d}], got {k}")

        # 1. center with the training mean
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        # 2. covariance matrix (d x d)
        cov = Xc.T @ Xc / (n - 1)

        # 3. eigendecomposition; eigh returns eigenvalues in ascending order
        eigvals, eigvecs = np.linalg.eigh(cov)

        # 4. sort descending; clip tiny negative values from round-off
        order = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[order], 0.0, None)
        eigvecs = eigvecs[:, order]

        # An eigenvector's sign is arbitrary (v and -v are both valid).
        # Fix it so the largest-magnitude entry is positive, which makes
        # results identical from run to run.
        biggest = np.argmax(np.abs(eigvecs), axis=0)
        signs = np.sign(eigvecs[biggest, np.arange(d)])
        signs[signs == 0] = 1.0
        eigvecs = eigvecs * signs

        # 5. keep the top k directions as rows
        self.components_ = eigvecs[:, :k].T
        self.explained_variance_ = eigvals[:k]
        self.explained_variance_ratio_ = eigvals[:k] / eigvals.sum()
        # full spectrum, kept for the explained-variance plot
        self.all_variance_ratio_ = eigvals / eigvals.sum()
        self.n_components_ = k
        self.n_features_in_ = d
        return self

    def _check_fitted(self):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA is not fitted yet; call fit first")

    def transform(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        self._check_fitted()
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_


def components_for_variance(variance_ratio, target):
    """Smallest k whose cumulative explained variance reaches `target`."""
    return int(np.searchsorted(np.cumsum(variance_ratio), target) + 1)


# ---------------------------------------------------------------------------
# Verification against scikit-learn, and the explained-variance figure
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.preprocessing import StandardScaler

    from config import K_LIST, RESULTS_DIR
    from data import load_data

    RESULTS_DIR.mkdir(exist_ok=True)
    X_train, *_ = load_data()
    Xs = StandardScaler().fit_transform(X_train)   # same preprocessing as the pipelines
    k = 50

    ours = PCA(n_components=k).fit(Xs)
    ref = SklearnPCA(n_components=k, svd_solver="full").fit(Xs)

    # explained-variance ratios should match
    ratio_err = np.max(np.abs(ours.explained_variance_ratio_ - ref.explained_variance_ratio_))

    # projections should match up to a sign flip per component
    Z_ours, Z_ref = ours.transform(Xs), ref.transform(Xs)
    flip = np.sign(np.sum(Z_ours * Z_ref, axis=0))
    proj_err = np.max(np.abs(Z_ours - Z_ref * flip))

    # components should be orthonormal
    ortho_err = np.max(np.abs(ours.components_ @ ours.components_.T - np.eye(k)))

    # with all components, reconstruction is exact
    full = PCA().fit(Xs)
    recon_err = np.max(np.abs(full.inverse_transform(full.transform(Xs)) - Xs))

    checks = {
        "max |variance ratio difference| vs sklearn": ratio_err,
        "max |projection difference| vs sklearn (after sign alignment)": proj_err,
        "max |W W^T - I| (orthonormality)": ortho_err,
        "max |X - X_hat| with all 561 components": recon_err,
    }
    for name, value in checks.items():
        print(f"{name}: {value:.2e}")
    assert ratio_err < 1e-6 and proj_err < 1e-6 and ortho_err < 1e-8 and recon_err < 1e-8
    print("PCA matches scikit-learn.")

    # variance needed for common thresholds
    cum = np.cumsum(full.all_variance_ratio_)
    thresholds = {f"{int(t * 100)}%": components_for_variance(full.all_variance_ratio_, t)
                  for t in (0.90, 0.95, 0.99)}
    at_k = {int(kk): float(cum[kk - 1]) for kk in K_LIST}
    print("Components needed:", thresholds)
    print("Cumulative variance at study k values:",
          {kk: f"{v:.1%}" for kk, v in at_k.items()})

    with open(RESULTS_DIR / "pca_verification.json", "w") as f:
        json.dump({"checks": {k_: float(v) for k_, v in checks.items()},
                   "components_needed": thresholds,
                   "cumulative_variance_at_k": at_k}, f, indent=2)

    # figure: cumulative explained variance with the study's k values marked
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ks = np.arange(1, len(cum) + 1)
    ax.plot(ks, cum, color="#2a6f97", linewidth=2)
    for kk in K_LIST[:-1]:
        ax.plot(kk, cum[kk - 1], "o", color="#2a6f97", markersize=5)
        ax.annotate(f"k={kk}\n{cum[kk - 1]:.0%}", (kk, cum[kk - 1]),
                    textcoords="offset points", xytext=(6, -22), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of principal components k (log scale)")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    ax.set_title("Explained variance of the 561 standardized features")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pca_explained_variance.png", dpi=200)
    print("Saved results/pca_explained_variance.png")
