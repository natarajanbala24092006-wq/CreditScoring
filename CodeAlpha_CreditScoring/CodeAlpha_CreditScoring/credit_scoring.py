"""CodeAlpha Task 1: Credit Scoring Model (German Credit dataset)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, ConfusionMatrixDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load data
df = pd.read_csv("german_credit.csv")
# Target: 1 = default (bad credit), 0 = good credit
y = (df.pop("credit_risk") == 0).astype(int)
# Drop sensitive attributes so the model does not score on them
X = df.drop(columns=["personal_status_sex", "foreign_worker"])

# 2. Feature engineering
X["monthly_payment"] = X["amount"] / X["duration"]
X["amount_per_age"] = X["amount"] / X["age"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Preprocessing
prep = ColumnTransformer([
    ("num", StandardScaler(), selector(dtype_include="number")),
    ("cat", OneHotEncoder(handle_unknown="ignore"), selector(dtype_exclude="number")),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=42),
}

# 4. Train and evaluate; choose the best model by cross-validation on training data only
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows, fitted = [], {}
fig, ax = plt.subplots(figsize=(7, 5))
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "CV ROC-AUC": cv_auc,
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "Test ROC-AUC": roc_auc_score(y_test, prob)})
    fitted[name] = pipe
    RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)

results = pd.DataFrame(rows).set_index("Model").round(3)
print(results.to_string())
results.to_csv("results.csv")
ax.set_title("ROC curves (test set)")
fig.savefig("roc_curves.png", dpi=150, bbox_inches="tight")

# 5. Save the best model
best = results["CV ROC-AUC"].idxmax()
print("\nBest model:", best)
ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test,
                                      display_labels=["Good", "Default"])
plt.title(best)
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
joblib.dump(fitted[best], "credit_model.joblib")

# 6. Example: score one applicant
p = fitted[best].predict_proba(X_test.iloc[[0]])[0, 1]
print(f"Sample applicant default risk score: {p:.2f}")
