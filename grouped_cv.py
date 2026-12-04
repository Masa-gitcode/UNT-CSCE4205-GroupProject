"""
Subject-grouped cross-validation for model and hyperparameter selection.

Every fold validates on people whose data is absent from that fold's training
part, so validation scores estimate performance on unseen participants, the
same question the test set answers. Use it only inside the training set; the
test subjects are never touched during tuning.

Usage with a manual loop:

    for train, val in grouped_cv(X_train, y_train, subject_train):
        model.fit(X_train[train], y_train[train])
        ...

Usage with scikit-learn (GridSearchCV, cross_val_score):

    cv = list(grouped_cv(X_train, y_train, subject_train))
    GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro")
"""

import numpy as np
from sklearn.model_selection import GroupKFold

from config import N_FOLDS


def grouped_cv(X, y, groups, n_splits=N_FOLDS):
    """Yield (train_idx, val_idx) index arrays, one pair per fold.

    The splits are deterministic (GroupKFold without shuffling), so every
    method and every run sees exactly the same folds.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,)
    groups : array of shape (n_samples,)
        Subject ID for each row.
    n_splits : int
        Number of folds (default from config.N_FOLDS).
    """
    groups = np.asarray(groups)
    n = len(X)

    if not (len(y) == n and len(groups) == n):
        raise ValueError(
            f"X, y and groups must have the same length "
            f"(got {n}, {len(y)}, {len(groups)})"
        )

    n_subjects = len(np.unique(groups))
    if n_subjects < n_splits:
        raise ValueError(
            f"Need at least {n_splits} subjects for {n_splits} folds, "
            f"got {n_subjects}"
        )

    splitter = GroupKFold(n_splits=n_splits)
    for train, val in splitter.split(X, y, groups):
        # Leakage check. A real exception, not assert, because Python
        # skips assert statements when run with -O.
        overlap = set(groups[train]) & set(groups[val])
        if overlap:
            raise RuntimeError(f"Subjects in both train and validation: {overlap}")
        yield train, val


def fold_subjects(groups, n_splits=N_FOLDS):
    """Return the validation subject IDs of each fold, as a list of lists.

    For the report's split definitions and the README, so anyone can see
    exactly which participants each fold held out.
    """
    groups = np.asarray(groups)
    dummy = np.zeros(len(groups))
    return [
        sorted(int(s) for s in np.unique(groups[val]))
        for _, val in grouped_cv(dummy, dummy, groups, n_splits)
    ]


if __name__ == "__main__":
    # Print the fold definitions for the real training set.
    from data import load_data

    _, _, subject_train, _, _, _ = load_data()
    for i, subjects in enumerate(fold_subjects(subject_train), start=1):
        rows = int(np.isin(subject_train, subjects).sum())
        print(f"Fold {i}: validation subjects {subjects} ({rows} rows)")
