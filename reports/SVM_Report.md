# Member 3 Report: Preprocessing, Class Imbalance and SVM

## 1. Data
Input: Member 2's `cleaned_signal_data.csv` with 1,567 rows, 440 sensor features, `Time` and `Pass/Fail` (-1 = Pass, 1 = Fail). It still has 10,832 missing values in 388 columns. There are 1,463 Pass (93.36%) and 104 Fail (6.64%) records.

## 2. Methodology
1. `Time` was excluded and the target separated.
2. An 80:20 stratified split (`random_state=42`) gave 1,253 training rows (83 Fail) and 314 test rows (21 Fail).
3. A pipeline applied median imputation, `StandardScaler` and then the SVM, so preprocessing was learned from training data only.
4. Three imbalance strategies were compared: none, `class_weight='balanced'` and SMOTE (training folds only; 1,170 samples per class on the full training set).
5. `GridSearchCV` with 5-fold `StratifiedKFold` searched linear (C = 0.001 to 1) and RBF kernels (C = 0.1 to 100; gamma = scale, 0.0001, 0.001, 0.01). Selection used Fail-class F1.

The SMOTE results reported below were obtained using the `SMOTE` implementation from the `imbalanced-learn` library. The library was available in the notebook environment, and SMOTE was applied through an `ImbPipeline` to handle class imbalance during model training and cross-validation. The default value of k-neighbors was 5.

## 3. Cross-validation results
| Strategy (best setting) | Fail F1 | Fail recall | Fail precision |
|---|---|---|---|
| Balanced weights, RBF, C=0.1, gamma=scale | **0.213** | 0.374 | 0.150 |
| SMOTE, RBF, C=1, gamma=0.001 | 0.182 | 0.299 | 0.140 |
| None, linear, C=1 | 0.177 | 0.252 | 0.139 |

The differences are within fold-to-fold variation, so no strategy is clearly superior.

## 4. Final model
RBF SVM, C = 0.1, gamma = scale, balanced class weights.

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.853 | 0.806 |
| Balanced accuracy | 0.826 | 0.631 |
| Fail precision | 0.283 | 0.155 |
| Fail recall | 0.795 | 0.429 |
| Fail F1 | 0.418 | 0.228 |
| ROC-AUC | 0.923 | 0.691 |
| Average precision | 0.608 | 0.147 |

Test confusion matrix: 244 Pass correct, 49 false alarms, 12 failures missed, 9 failures detected.

Figures are in `results/`: `svm_class_distribution.png`, `svm_smote_balance.png` and `svm_evaluation_plots.png`.

## 5. Discussion and conclusion
The SVM detects some failures, but it is not reliable enough for production screening: it misses 12 of 21 failures, and only 9 of its 58 Fail alerts are correct. Its accuracy is lower than the 0.933 obtained by always predicting Pass, which shows why accuracy is unsuitable for this problem. The gap between training and test scores indicates overfitting, likely helped by having 440 features and only 83 training failures.

## 6. Limitations and future work
- Random split on time-ordered data may be optimistic.
- Member 2 removed columns using the full dataset (the target was not used).
- The test set has only 21 failures, so its scores are uncertain.
- Some selected C values lie at the edge of the search grid.
- Future work: test Member 4's reduced features or PCA inside the pipeline, and tune the decision threshold using cross-validation.

## 7. Saved model
`models/svm_pipeline.joblib` holds the fitted imputer, scaler and SVM. It expects the same 440 columns, without `Time`. It was created with scikit-learn 1.6.1.
