"""
This svm.py builds the RBF-SVM, tunes C and gamma with grouped CV, and trains and evaluates the final model.
"""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from config import SVM_C_GRID, SVM_GAMMA_GRID
from grouped_cv import grouped_cv
import time
import numpy as np

# Build svm functions
def make_svm(C, gamma):
    return make_pipeline(StandardScaler(),SVC(kernel="rbf", C=C, gamma=gamma))

# Take training feature, label, and group ID
def tune_svm(X, y, groups):
    best_score, best_params = -1, None
    # 
    for C in SVM_C_GRID:
        for gamma in SVM_GAMMA_GRID:
            scores = []
            # Create a model and then train, get prediction for validation
            for train, val in grouped_cv(X, y, groups):
                model = make_svm(C, gamma).fit(X[train], y[train])
                pred = model.predict(X[val])
                scores.append(f1_score(y[val], pred, average="macro"))
            # Get average score in the fold
            mean = np.mean(scores)
            # Print rach pair and their score
            print(f"C={C}, gamma={gamma}: macro-F1={mean:.4f}")
            # check which score is better 
            if mean > best_score:
                best_score, best_params = mean, (C, gamma)
    return best_params, best_score

# Check and turn scale into number 
def numeric_gamma(X, gamma):
    if gamma != "scale":
        return gamma
    X_std = StandardScaler().fit_transform(X)
    return 1.0 / (X_std.shape[1] * X_std.var())
    
def evaluate_svm(X_train, y_train, X_test, y_test, groups_test, C, gamma):
    model = make_svm(C, gamma)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    pred = model.predict(X_test)
    pred_time = time.perf_counter() - start

    per_participant = {
        int(p): f1_score(y_test[groups_test == p], pred[groups_test == p], average="macro")
        for p in np.unique(groups_test)
    }

    results = {
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "accuracy": accuracy_score(y_test, pred),
        "confusion": confusion_matrix(y_test, pred),
        "fit_time": fit_time,
        "pred_time": pred_time,
        "pred": pred,
        "per_participant_f1": per_participant,
    }

    print("macro-F1:", results["macro_f1"])
    print("accuracy:", results["accuracy"])
    print("fit time (s):", results["fit_time"])
    print("prediction time (s):", results["pred_time"])
    print("confusion matrix:")
    print(results["confusion"])
    for p, s in results["per_participant_f1"].items():
        print(f"participant {p}: {s:.4f}")

    return results

"""
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Fake training data: 10 participants, 30 rows each
    groups_train = np.repeat(np.arange(10), 30)
    y_train = np.tile(np.arange(6), 50)
    X_train = rng.normal(size=(300, 20)) + y_train[:, None] * 0.5

    # Fake test data: 3 other participants, 30 rows each
    groups_test = np.repeat(np.arange(10, 13), 30)
    y_test = np.tile(np.arange(6), 15)
    X_test = rng.normal(size=(90, 20)) + y_test[:, None] * 0.5

    (C, gamma), score = tune_svm(X_train, y_train, groups_train)
    gamma = numeric_gamma(X_train, gamma)
    print("Best:", C, gamma, score)

    evaluate_svm(X_train, y_train, X_test, y_test, groups_test, C, gamma)
"""