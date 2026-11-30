# Random seed using for 
# shuffling batches, initializing weightsm spliting
SEED = 42
# Number for cross validation folds
N_FOLDS = 5
# C value for SVM
SVM_C_GRID = [0.1, 1, 10, 100]
# Ganma for RBF kernel's reach 
SVM_GAMMA_GRID = ["scale", 0.001, 0.01]
# Learning rate for gradient descent
SOFTMAX_LR = 0.1
# L2 regularization strength
SOFTMAX_L2 = 1e-5
# Mini-batch size for SGD
BATCH_SIZE = 150
# Number of full passes over the training data
EPOCHS = 50
# PCA component counts for the focused study (561 = no PCA)
K_LIST = [5, 10, 20, 50, 100, 200, 561]