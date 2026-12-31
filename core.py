"""Load data, compare four classifiers, return the best one with its test metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA = Path(__file__).parent / "data"
DISEASES = ["Diabetes", "Heart disease", "Breast cancer"]


def load(disease):
    """Return (features, target) where target 1 means the disease is present."""
    if disease == "Diabetes":
        cols = ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness", "Insulin",
                "BMI", "Diabetes pedigree", "Age", "target"]
        df = pd.read_csv(DATA / "diabetes.csv", names=cols)
        df[cols[1:6]] = df[cols[1:6]].replace(0, np.nan)  # zero means not recorded
    elif disease == "Heart disease":
        df = pd.read_csv(DATA / "heart.csv").drop_duplicates()
        cols = ["resting_bp_s", "cholesterol", "st_slope"]
        df[cols] = df[cols].replace(0, np.nan)
    else:
        raw = load_breast_cancer(as_frame=True)
        return raw.data, 1 - raw.target  # flip so that 1 = malignant
    return df.drop(columns="target"), df["target"].astype(int)


def candidates():
    def build(model):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    return {
        "Logistic Regression": build(LogisticRegression(max_iter=5000)),
        "SVM": build(CalibratedClassifierCV(SVC(), ensemble=False)),
        "Random Forest": build(RandomForestClassifier(200, min_samples_leaf=3, random_state=42)),
        "XGBoost": build(XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                       random_state=42, n_jobs=1)),
    }


def train(disease):
    X, y = load(disease)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    models = candidates()
    cv = {n: cross_val_score(m, X_train, y_train, cv=folds, scoring="roc_auc").mean()
          for n, m in models.items()}
    rows, confusion = [], {}  # test probabilities per model
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        rows.append({"Model": name, "CV ROC-AUC": cv[name],
                     "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred),
                     "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred),
                     "Test ROC-AUC": roc_auc_score(y_test, prob)})
        confusion[name] = prob
    best = max(cv, key=cv.get)  # chosen on training folds only, never on test data
    return {"best": best, "model": models[best], "scores": pd.DataFrame(rows).round(3),
            "y_test": y_test.to_numpy(), "prob": confusion[best], "X": X, "rows": len(X)}


if __name__ == "__main__":
    for d in DISEASES:
        r = train(d)
        print(f"\n{d} ({r['rows']} patients), selected: {r['best']}")
        print(r["scores"].to_string(index=False))
