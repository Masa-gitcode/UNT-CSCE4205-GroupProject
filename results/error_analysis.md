# Error analysis (KNN, RBF-SVM, PCA + Softmax)

Test set: 2947 windows from 9 unseen participants.

## Per-class F1

| Class | KNN | RBF-SVM | PCA + Softmax |
|---|---|---|---|
| Walking | 0.895 | 0.976 | 0.984 |
| Walking Upstairs | 0.883 | 0.960 | 0.975 |
| Walking Downstairs | 0.837 | 0.966 | 0.989 |
| Sitting | 0.830 | 0.910 | 0.915 |
| Standing | 0.870 | 0.925 | 0.928 |
| Laying | 0.970 | 1.000 | 1.000 |

## Most confused pairs (true → predicted)

- **KNN:** Sitting → Standing: 108 (22.0% of Sitting); Walking Downstairs → Walking Upstairs: 57 (13.6% of Walking Downstairs); Walking Downstairs → Walking: 56 (13.3% of Walking Downstairs)
- **RBF-SVM:** Sitting → Standing: 61 (12.4% of Sitting); Standing → Sitting: 22 (4.1% of Standing); Walking Downstairs → Walking Upstairs: 19 (4.5% of Walking Downstairs)
- **PCA + Softmax:** Sitting → Standing: 59 (12.0% of Sitting); Standing → Sitting: 20 (3.8% of Standing); Walking Upstairs → Walking: 10 (2.1% of Walking Upstairs)

## Where errors fall

| Method | Errors | Within static (sit/stand/lay) | Within dynamic (walk/up/down) | Across groups |
|---|---|---|---|---|
| KNN | 341 | 167 | 172 | 2 |
| RBF-SVM | 129 | 83 | 44 | 2 |
| PCA + Softmax | 104 | 79 | 24 | 1 |

## Per-participant macro-F1

| Subject | KNN | RBF-SVM | PCA + Softmax |
|---|---|---|---|
| 2 | 0.917 | 0.980 | 0.976 |
| 4 | 0.900 | 0.959 | 0.971 |
| 9 | 0.854 | 0.895 | 0.923 |
| 10 | 0.817 | 0.893 | 0.884 |
| 12 | 0.887 | 0.966 | 0.969 |
| 13 | 0.886 | 0.987 | 0.997 |
| 18 | 0.787 | 0.968 | 0.980 |
| 20 | 0.885 | 0.944 | 0.959 |
| 24 | 0.936 | 0.987 | 1.000 |

- Hardest 3 for KNN: subjects [18, 10, 9]
- Hardest 3 for RBF-SVM: subjects [10, 9, 20]
- Hardest 3 for PCA + Softmax: subjects [10, 9, 20]
- Rank correlation of participant difficulty, KNN vs RBF-SVM: 0.60
- Rank correlation of participant difficulty, KNN vs PCA + Softmax: 0.50
- Rank correlation of participant difficulty, RBF-SVM vs PCA + Softmax: 0.97

## Windows every method gets wrong

48 windows (1.6% of the test set).

By true class: Walking Upstairs 2, Walking Downstairs 6, Sitting 33, Standing 7

By subject: 2: 1, 4: 5, 9: 11, 10: 16, 12: 6, 13: 1, 18: 5, 20: 3
