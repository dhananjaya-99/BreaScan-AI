from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

csv_file = next(Path("data").rglob("data.csv"))
df = pd.read_csv(csv_file).dropna(axis=1, how="all")
df = df.drop(columns=[c for c in df.columns if c.lower() in ("id", "unnamed: 32")], errors="ignore")

y = (df["diagnosis"].astype(str).str.upper() == "M").astype(int).values
X = df.drop(columns=["diagnosis"]).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", CalibratedClassifierCV(SVC(C=2.0, kernel="rbf", random_state=42), ensemble=False)),
])
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(alpha=1.0, max_iter=1000, random_state=42)),
])
hgb_pipe = Pipeline([
    ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)),
])
ensemble = VotingClassifier(
    estimators=[("svm", svm_pipe), ("lr", lr_pipe), ("hgb", hgb_pipe)],
    voting="soft",
)

ensemble.fit(X_train, y_train)
y_prob = ensemble.predict_proba(X_test)[:, 1]

for thresh in [0.50, 0.40, 0.35]:
    y_pred = (y_prob >= thresh).astype(int)
    print(f"\n--- Threshold = {thresh:.2f} | Test Acc = {accuracy_score(y_test, y_pred)*100:.2f}% ---")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(ensemble, Path("models/breast_cancer_tabular.joblib"))
print("\nSaved clean ensemble to models/breast_cancer_tabular.joblib")