"""
This group_cv file has a function of data splits, train and validation.
"""

from config import N_FOLDS
from sklearn.model_selection import GroupKFold

def grouped_cv(X, y, group, n_splits=N_FOLDS):
    # set splitter here
    splitter = GroupKFold(n_splits=n_splits)
    # number of row for each train and validation
    for train, validation in splitter.split(X, y,group):
        # Checking leakage here
        # No duplication, continue with no error.
        assert set(group[train]).isdisjoint(group[validation])
        # Genate function within 1 fold
        yield train, validation