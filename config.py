"""
Shared settings for the CSCE 4205 HAR group project.

Our scripts import their settings from here, so all three methods run under
exactly the same protocol.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Random seed for SGD batch shuffling and weight initialization.
# (GroupKFold below is deterministic, so the CV splits do not depend on it.)
SEED = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "UCI HAR Dataset"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Dataset facts (used as sanity checks when loading)
# ---------------------------------------------------------------------------
N_FEATURES = 561
N_TRAIN_ROWS = 7352
N_TEST_ROWS = 2947
N_TRAIN_SUBJECTS = 21
N_TEST_SUBJECTS = 9

# Class IDs and names, from activity_labels.txt in the UCI download
LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

# ---------------------------------------------------------------------------
# Cross-validation (model and hyperparameter selection, training set only)
# ---------------------------------------------------------------------------
# Grouped by subject: with 21 training subjects, each fold validates on 4-5
# people who were never seen in that fold's training data.
N_FOLDS = 5
# Primary metric for every tuning decision
SCORING = "f1_macro"

# ---------------------------------------------------------------------------
# Method 1: KNN
# ---------------------------------------------------------------------------
# Extends well past 11, the edge of the first grid. Grouped CV over this grid
# picks k = 31 (macro-F1 0.873 vs 0.871 at k = 11), an interior value.
KNN_K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 25, 31, 41, 51]

# ---------------------------------------------------------------------------
# Method 2: RBF-kernel SVM
# ---------------------------------------------------------------------------
# C: penalty on margin violations (larger = fits training data more tightly)
# Both grids extend one step past the first run's best values (C=100,
# gamma=1e-4 were on the grid edge), so the values chosen at k = 561 are
# interior. At k = 10 and 20 the best C is 1000, the top of the grid;
# C = 10,000 was checked there and scores lower.
SVM_C_GRID = [0.1, 1, 10, 100, 1000]
# gamma: reach of each support vector (larger = more local, wigglier boundary).
# "scale" = 1 / (n_features * X.var()), about 1/561 after standardization.
SVM_GAMMA_GRID = ["scale", 1e-5, 1e-4, 1e-3, 1e-2]

# ---------------------------------------------------------------------------
# Method 3: PCA + softmax regression (own mini-batch SGD)
# ---------------------------------------------------------------------------
# All three are selected together by grouped CV, as stated in the proposal.
# The proposal's grids (k <= 200, lr in {0.01, 0.1}, lambda <= 1e-3) put the
# first run's choice on the edge of all three, so each grid was widened until
# the choice is inside it or at a natural limit: lambda = 0 (no penalty), or
# k = 470, every component with non-zero variance (the other 91 of the 561
# directions are exact linear dependencies between features, variance below
# 1e-12, so rescaling them would only amplify round-off).
# Number of PCA components fed to the softmax classifier
SOFTMAX_PCA_K_GRID = [20, 50, 100, 200, 300, 400, 470]
# Step size for each gradient update
SOFTMAX_LR_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0]
# L2 penalty strength (lambda in loss + lambda/2 * ||W||^2)
SOFTMAX_L2_GRID = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
# Rows per mini-batch
BATCH_SIZE = 150
# Full passes over the training data
EPOCHS = 50

# ---------------------------------------------------------------------------
# Focused study: number of PCA components for the RBF-SVM
# ---------------------------------------------------------------------------
# 561 = no PCA (full feature set, the reference point).
# C and gamma are re-tuned with SVM_C_GRID / SVM_GAMMA_GRID at every k,
# because a gamma tuned at 561 dimensions is mis-scaled at small k.
K_LIST = [5, 10, 20, 50, 100, 200, 561]
# Prediction time is the median of this many repeated runs
N_TIMING_REPEATS = 5
