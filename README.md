# UNT-CSCE4205-GroupProject
In UNT CSCE4205 group project, we will train and compare three methods on the 561 engineered features: KNN, RBF-kernel SVM, and PCA + multinomial logistic regression.


## Dataset
We used the UCI Human Activity Recognition (HAR) dataset for our project. This dataset contains six different human activities.

Dataset link: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Download and extract the dataset into the `Data/UCI HAR Dataset` folder.

## Installation
Install the required libraries using:

`python -m pip install -r requirements.txt`


## Run KNN

To run the KNN model, use:

`python baselines.py`


## KNN Method
First, we standardized the features using StandardScaler within each training fold. Then, we used five-fold grouped cross-validation to find the best K value. We tested K values of 1, 3, 5, 7, 9, and 11. Based on the validation results, we selected K = 11.

## KNN Results
- Best K value: 11
- Validation Macro-F1: 87.07%
- Test Accuracy: 88.43%
- Test Macro-F1: 88.09%

We also calculated the confusion matrix, training time, prediction time, and performance of each testing participant.


## KNN Experimental Environment
The KNN model was trained and tested on a computer with the following specifications:

- CPU: 13th Gen Intel Core i7-1355U
- RAM: 16 GB
- Operating System: Windows
- Python: 3.14.7
- Scikit-learn: 1.9.1

## PCA, evaluation and focused study (Taha)

### Files
- `pca.py`: PCA written from scratch with NumPy (center with the training mean, covariance matrix, `np.linalg.eigh`, top-k eigenvectors). Follows the scikit-learn estimator API so it is refit inside every CV fold. `python pca.py` checks it against scikit-learn's PCA.
- `evaluate.py`: shared evaluation used by every method: macro-F1, accuracy, confusion matrix, per-participant macro-F1 and its spread, per-class F1, training time, prediction time (median of 5 runs), hardware. Saves `results/<name>.json`, `<name>_preds.npz` and `<name>_cm.png`.
- `study_pca_k.py`: the focused study (see below).
- `error_analysis.py`: compares the methods' test errors (per-class F1, one confusion matrix per method, confused pairs, hardest participants, windows every method gets wrong).
- `robustness_checks.py`: the checks behind the study's claims (paired fold and per-participant comparisons, per-class changes, support vectors with C and γ held fixed, KNN's neighbours curve). Writes `results/robustness.json`.

### Reproduce
```
python grouped_cv.py        # prints the CV fold definitions below
python pca.py               # PCA check vs scikit-learn + explained-variance figure
python study_pca_k.py       # focused study (about 10 minutes on a laptop CPU)
python softmax.py           # method 3: tune, test, verify (about 4 minutes)
python robustness_checks.py # paired comparisons and controls (about 3 minutes)
python error_analysis.py    # compares every method whose predictions are in results/
```

`error_analysis.py` reads `results/knn_preds.npz`, `results/study_svm_k561_preds.npz` (the RBF-SVM on all 561 features) and `results/softmax_preds.npz` (from `softmax.py`). The KNN file comes from Prasanna's model run through the shared evaluation:

```
python -c "from baselines import knn_model; from data import load_data; from evaluate import evaluate; X, y, _, Xt, yt, st = load_data(); evaluate(knn_model(11), X, y, Xt, yt, st, name='knn')"
```

Any method saves its predictions the same way: `evaluate(pipeline, X_train, y_train, X_test, y_test, subject_test, name="softmax")`.

### Split definitions
Official UCI split: 21 training subjects, 9 test subjects (2, 4, 9, 10, 12, 13, 18, 20, 24). Tuning uses GroupKFold (5 folds, deterministic) inside the training set:

| Fold | Validation subjects | Rows |
|---|---|---|
| 1 | 14, 15, 19, 25 | 1420 |
| 2 | 6, 16, 21, 22 | 1420 |
| 3 | 3, 11, 17, 26 | 1417 |
| 4 | 1, 7, 23, 30 | 1410 |
| 5 | 5, 8, 27, 28, 29 | 1685 |

### PCA verification
Against scikit-learn on the standardized training set (k = 50): explained-variance ratios agree to 1e-16 and projections to 5e-12 (after per-component sign alignment); components are orthonormal to 2e-15; reconstruction with all 561 components is exact to 5e-14. Components needed: 63 for 90% of the variance, 102 for 95%, 179 for 99%.

### Focused study: PCA components vs RBF-SVM
Pipeline: StandardScaler, our PCA(k), RBF-SVM. For every k, C and γ are re-tuned with grouped 5-fold CV over C ∈ {0.1, 1, 10, 100, 1000} and γ ∈ {scale, 1e-5, 1e-4, 1e-3, 1e-2}; the grid was extended once after the first run put C = 100 and γ = 1e-4 on its edge, and C = 10,000 was checked and scored lower at k = 10 and 20. The test set is scored once per k with the selected values. "Fixed-γ CV" keeps the C and γ chosen at k = 561 for every k (ablation).

| k | Variance kept | Best C | Best γ | CV macro-F1 (mean ± std) | Fixed-γ CV | Test macro-F1 | Support vectors | Predict time (s) |
|---|---|---|---|---|---|---|---|---|
| 5 | 64.6% | 10 | 0.0001 | 0.794 ± 0.040 | 0.790 | 0.787 | 3723 | 0.33 |
| 10 | 70.8% | 1000 | 0.0001 | 0.844 ± 0.047 | 0.840 | 0.844 | 2132 | 0.24 |
| 20 | 77.4% | 1000 | 0.0001 | 0.881 ± 0.047 | 0.881 | 0.887 | 1525 | 0.22 |
| 50 | 87.5% | 100 | 0.001 | 0.897 ± 0.046 | 0.893 | 0.912 | 1363 | 0.22 |
| 100 | 94.9% | 10 | 0.001 | 0.914 ± 0.044 | 0.912 | 0.936 | 1519 | 0.36 |
| 200 | 99.4% | 100 | 0.0001 | 0.929 ± 0.044 | 0.929 | 0.949 | 1099 | 0.45 |
| 561 (no PCA) | 100.0% | 100 | 0.0001 | 0.932 ± 0.046 | 0.932 | 0.956 | 1115 | 0.92 |

Timing above was measured on a 2-core Intel Xeon (2.1 GHz) cloud machine; re-run `study_pca_k.py` on your own machine for the hardware you report. Prediction time includes standardization and the PCA projection.

### Robustness checks (`robustness_checks.py`)

- **Paired comparison.** All k share the same 5 folds, so k is compared with no PCA fold by fold. k = 200 is 0.23 ± 0.29 points lower (4 of 5 folds), too small to call; from k = 100 down every fold is lower (k = 100: 1.78 ± 1.16 points). On the 9 test people, k = 200 is 0.75 ± 0.94 points lower (6 of 9) and k = 100 is 2.08 ± 2.21 lower (8 of 9).
- **Which classes degrade first.** Sitting is the weakest class at every k, and loses the most by k = 10 (23.2 points). The stairs classes slip first: at k = 100 walking upstairs and downstairs lose 4.4 and 4.5 points while sitting loses 0.4.
- **Support vectors are not a tuning artifact.** With C = 100 and γ = 1e-4 held at their k = 561 values, support vectors still grow from 1,115 (k = 561) to 3,111 (k = 5), and prediction time stops improving below about k = 50 (0.24–0.28 s).
- **KNN is not under-tuned.** Its grouped-CV macro-F1 is flat from k = 11 to 51 (0.870–0.873) and falls after that (0.864 at 101), so the reported k = 11 is within 0.3 points of the best.

## Method 3: own PCA + softmax regression (`softmax.py`)
Pipeline: StandardScaler, our PCA(k), each component rescaled to unit variance, then our own softmax (multinomial logistic) regression trained with mini-batch SGD: batches of 150, 50 epochs, constant step size, seed 42, weights starting at zero. The gradient is derived by hand: Z^T (P - Y) / n + λW for the weights and the column sums of (P - Y) / n for the bias, where P are the predicted class probabilities and Y the one-hot labels. The rescaling matters for SGD: on the standardized features the first principal component has about 540 times the variance of the 100th, so no single step size suits every component.

k, the step size and λ are chosen together by grouped 5-fold CV on the same folds: k ∈ {20, 50, 100, 200, 300, 400, 470}, step ∈ {1e-4, 1e-3, 1e-2, 0.1, 1}, λ ∈ {0, 1e-3, 1e-2, 0.1, 1}. The proposal's grids (k ≤ 200, step 0.01 or 0.1, λ ≤ 1e-3) put the first run's choice on the edge of all three, so each grid was widened until the choice is inside it or at a natural limit: λ = 0, or k = 470, every component with non-zero variance (the other 91 of the 561 directions are exact linear dependencies between features, variance below 1e-12).

| k | 20 | 50 | 100 | 200 | 300 | 400 | 470 |
|---|---|---|---|---|---|---|---|
| Best CV macro-F1 | 0.877 | 0.895 | 0.909 | 0.929 | 0.935 | 0.937 | 0.946 |

Selected: k = 470, step 0.001, λ = 0 (CV macro-F1 0.946 ± 0.037). Near the choice the step size and λ barely matter: at k = 470, every step of 1e-4 or 1e-3 with λ ≤ 0.1 scores 0.945 to 0.946. Unlike the RBF-SVM, which gains little past 200 components (CV 0.929 at 200, 0.932 at 561), the softmax keeps improving up to the last component with non-zero variance: once rescaled, small-variance directions count as much as large ones, and some of them separate the classes.

**Verification** (`results/softmax_verification.json`, `results/softmax_loss_curve.png`): the hand-derived gradient matches central finite differences to a relative error of 5e-10; and on the selected features with λ = 0.01, our SGD (step 0.01, 500 epochs) ends within 0.14% of the optimal objective found by scikit-learn's LBFGS solver for the same loss, with the same test prediction on 99.76% of windows.

**Test results** (scored once): macro-F1 0.965, accuracy 0.965, per-participant macro-F1 0.962 ± 0.037 (worst 0.884, subject 10), training 0.94 s, prediction 0.043 s on the same 2-core Xeon. Against the RBF-SVM on all 561 features: 0.9 points higher on test and higher for 7 of 9 test participants, but higher on only 3 of the 5 CV folds (+1.4 ± 3.2 points), so the two are close. Both beat KNN on all 9 test participants, and the softmax predicts about 20 times faster than the SVM.

## External code
scikit-learn provides StandardScaler, KNeighborsClassifier, SVC, GridSearchCV, GroupKFold and the metrics; `softmax.py` uses its LogisticRegression only as a reference in the solver check. PCA, the softmax regression and its SGD, the evaluation and study code, and the error analysis are our own.
