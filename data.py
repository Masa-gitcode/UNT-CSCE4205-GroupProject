from pathlib import Path
import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "Data" / "UCI HAR Dataset"

def load_data():
    X_train = np.loadtxt(DATA_PATH / "train/X_train.txt")
    y_train = np.loadtxt(DATA_PATH / "train/y_train.txt", dtype=int)
    subject_train = np.loadtxt(DATA_PATH / "train/subject_train.txt", dtype=int)

    X_test = np.loadtxt(DATA_PATH / "test/X_test.txt")
    y_test = np.loadtxt(DATA_PATH / "test/y_test.txt", dtype=int)
    subject_test = np.loadtxt(DATA_PATH / "test/subject_test.txt", dtype=int)

    return X_train, y_train, subject_train, X_test, y_test, subject_test