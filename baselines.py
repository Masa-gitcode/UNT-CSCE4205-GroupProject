import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from data import load_data

def knn_model(k):
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
)

    return model