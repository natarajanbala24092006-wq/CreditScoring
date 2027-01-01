# Credit Scoring Model (CodeAlpha Task 1)

Predicts whether a loan applicant is likely to default.

## Dataset
German Credit data (1000 applicants, 30% defaults), from
https://github.com/selva86/datasets (originally UCI Statlog German Credit).

## Method
- Engineered features: `monthly_payment`, `amount_per_age`
- Removed sensitive columns: `personal_status_sex`, `foreign_worker` (age is still used)
- Scaling and one-hot encoding in a scikit-learn Pipeline (no data leakage)
- 80/20 stratified split; best model chosen by 5-fold cross-validation ROC-AUC

## Results (200 test applicants)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.552 | 0.800 | 0.653 | 0.807 |
| Decision Tree | 0.650 | 0.443 | 0.650 | 0.527 | 0.674 |
| Random Forest (selected) | 0.750 | 0.564 | 0.733 | 0.638 | 0.810 |

## Run
    pip install -r requirements.txt
    python credit_scoring.py

Outputs: `results.csv`, `roc_curves.png`, `confusion_matrix.png`, `credit_model.joblib`

## Limitations
Small, old dataset; a learning project, not for real lending decisions.
