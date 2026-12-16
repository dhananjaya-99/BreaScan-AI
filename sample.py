import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Load data and set 1 = Malignant, 0 = Benign
data = load_breast_cancer()
X = data.data
y = (data.target == 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Define candidate pipelines (scaling inside Pipeline prevents data leakage)
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ]),
    "RBF SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=2.0, kernel="rbf", probability=True, random_state=42))
    ]),
    "Gradient Boosting": Pipeline([
        ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=42))
    ]),
}

# 3. Evaluate with 5-fold Stratified Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "recall", "roc_auc"]

for name, pipe in models.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    print(
        f"{name:20s} | "
        f"Acc: {scores['test_accuracy'].mean():.4f} | "
        f"Recall (Malignant): {scores['test_recall'].mean():.4f} | "
        f"ROC-AUC: {scores['test_roc_auc'].mean():.4f}"
    )

# 4. Train best model on full training set and evaluate on held-out test set
best_model = models["RBF SVM"]
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\nHeld-Out Test Set Report:")
print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))