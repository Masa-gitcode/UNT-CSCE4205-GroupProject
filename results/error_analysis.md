# Error analysis (KNN, RBF-SVM)

Test set: 2947 windows from 9 unseen participants.

## Per-class F1

| Class | KNN | RBF-SVM |
|---|---|---|
| Walking | 0.895 | 0.976 |
| Walking Upstairs | 0.883 | 0.960 |
| Walking Downstairs | 0.837 | 0.966 |
| Sitting | 0.830 | 0.910 |
| Standing | 0.870 | 0.925 |
| Laying | 0.970 | 1.000 |

## Most confused pairs (true → predicted)

- **KNN:** Sitting → Standing: 108 (22.0% of Sitting); Walking Downstairs → Walking Upstairs: 57 (13.6% of Walking Downstairs); Walking Downstairs → Walking: 56 (13.3% of Walking Downstairs)
- **RBF-SVM:** Sitting → Standing: 61 (12.4% of Sitting); Standing → Sitting: 22 (4.1% of Standing); Walking Downstairs → Walking Upstairs: 19 (4.5% of Walking Downstairs)

## Where errors fall

| Method | Errors | Within static (sit/stand/lay) | Within dynamic (walk/up/down) | Across groups |
|---|---|---|---|---|
| KNN | 341 | 167 | 172 | 2 |
| RBF-SVM | 129 | 83 | 44 | 2 |

## Per-participant macro-F1

| Subject | KNN | RBF-SVM |
|---|---|---|
| 2 | 0.917 | 0.980 |
| 4 | 0.900 | 0.959 |
| 9 | 0.854 | 0.895 |
| 10 | 0.817 | 0.893 |
| 12 | 0.887 | 0.966 |
| 13 | 0.886 | 0.987 |
| 18 | 0.787 | 0.968 |
| 20 | 0.885 | 0.944 |
| 24 | 0.936 | 0.987 |

- Hardest 3 for KNN: subjects [18, 10, 9]
- Hardest 3 for RBF-SVM: subjects [10, 9, 20]
- Rank correlation of participant difficulty, KNN vs RBF-SVM: 0.60

## Windows every method gets wrong

78 windows (2.6% of the test set).

By true class: Walking Upstairs 8, Walking Downstairs 20, Sitting 40, Standing 10

By subject: 2: 4, 4: 8, 9: 15, 10: 20, 12: 6, 13: 4, 18: 10, 20: 11
