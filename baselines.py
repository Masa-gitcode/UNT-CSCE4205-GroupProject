import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data import load_data
from grouped_cv import grouped_cv

def knn_model(k):
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    return model


def tune_knn(X, y, subjects):
    k_values = [1, 3, 5, 7, 9, 11]
    best_k = None
    best_score = -1

    for k in k_values:
        scores = []

        for train, validation in grouped_cv(X, y, subjects):
            model = knn_model(k)
            model.fit(X[train], y[train])
            y_pred = model.predict(X[validation])
            score = f1_score(y[validation], y_pred, average="macro")
            scores.append(score) 

        avg_score = np.mean(scores)
        print(f"K = {k}, Macro-F1 = {avg_score:.4f}")

        if avg_score > best_score:
            best_score = avg_score
            best_k = k 

    return best_k, best_score

def evaluate_knn():
    X_train, y_train, subject_train, X_test, y_test, subject_test = load_data()
  
    assert set(subject_train).isdisjoint(subject_test)

    model = knn_model(11)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Macro-F1: {macro_f1:.4f}")
    print(f"Training Time: {training_time:.4f} seconds")
    print(f"Prediction Time: {prediction_time:.4f} seconds")
    print("Confusion Matrix:")
    print(cm)

    print("\nParticipant-Level Performance:")

    for subject in np.unique(subject_test):
        mask = subject_test == subject
        subject_accuracy = accuracy_score(y_test[mask], y_pred[mask])
        subject_f1 = f1_score(y_test[mask], y_pred[mask], average="macro")

        print(f"Subject {subject}: Accuracy = {subject_accuracy:.4f}, Macro-F1 = {subject_f1:.4f}")


if __name__ == "__main__":
    evaluate_knn()
