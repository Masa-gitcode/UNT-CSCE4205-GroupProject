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