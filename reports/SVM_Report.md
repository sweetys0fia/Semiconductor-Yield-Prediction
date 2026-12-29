# SVM Model Report

## 1. Dataset

- Dataset: Semiconductor Manufacturing Yield Prediction
- Total samples: 1567
- Sensor features: 440
- PASS samples: 1463
- FAIL samples: 104

## 2. Preprocessing

- Missing values: Median imputation
- Feature scaling: StandardScaler
- Train-test split: 80:20 with stratification
- Random state: 42
- Class imbalance strategies: Baseline, Class Weight and SMOTE

All preprocessing and resampling operations were performed within the training pipelines to prevent data leakage.

## 3. Cross-Validation

Five-fold StratifiedKFold cross-validation was used.

    Strategy  accuracy_mean  accuracy_std  balanced_accuracy_mean  balanced_accuracy_std  precision_mean  precision_std  recall_mean  recall_std  f1_mean  f1_std
    Baseline         0.9338        0.0018                  0.5000                  0.000          0.0000         0.0000       0.0000      0.0000   0.0000  0.0000
Class Weight         0.9202        0.0167                  0.5153                  0.025          0.1833         0.1528       0.0485      0.0464   0.0733  0.0646
       SMOTE         0.9274        0.0063                  0.5082                  0.023          0.0667         0.1333       0.0250      0.0500   0.0364  0.0727

## 4. Hyperparameter Tuning

Class Weight SVM:
- Best parameters: {'svm__C': 0.1, 'svm__gamma': 'scale'}
- Best CV F1-score: 0.2135

SMOTE SVM:
- Best parameters: {'svm__C': 1, 'svm__gamma': 0.001}
- Best CV F1-score: 0.1821

## 5. Test Set Evaluation

    Strategy  Accuracy  Balanced Accuracy  FAIL Precision  FAIL Recall  FAIL F1
Class Weight    0.8057             0.6307          0.1552       0.4286   0.2278
       SMOTE    0.8949             0.5458          0.1667       0.1429   0.1538

## 6. Selected Model

Class Weight SVM was selected based on its higher cross-validation FAIL F1-score.

- Accuracy: 0.8057
- Balanced Accuracy: 0.6307
- FAIL Precision: 0.1552
- FAIL Recall: 0.4286
- FAIL F1-score: 0.2278

The selected model correctly detected 9 out of 21 failed samples in the test set.

## 7. Conclusion

Class Weight SVM performed better than SMOTE SVM in detecting failed manufacturing samples.

Although its overall accuracy was lower, it achieved better FAIL recall and F1-score. However, its low precision indicates that further improvement is needed.

The selected model was saved as `models/svm_pipeline.joblib`.