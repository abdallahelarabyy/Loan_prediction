# model.py - Machine Learning Component
"""Loan approval prediction.

Everything that learns from the data (imputation, encoding, scaling and the
classifier) lives in one scikit-learn Pipeline. It is fit on the training split
only, so nothing from the test set leaks into training. The same fitted Pipeline
is saved and reused for prediction, so inputs at prediction time are processed
exactly like the training data.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TARGET = "Loan_Status"
# Loan_ID is an identifier, not a property of the applicant, so it is never used as a feature.
ID_COLUMN = "Loan_ID"

CATEGORICAL_FEATURES = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
RAW_NUMERIC_FEATURES = ["Dependents", "ApplicantIncome", "CoapplicantIncome",
                        "LoanAmount", "Loan_Amount_Term", "Credit_History"]
ENGINEERED_FEATURES = ["TotalIncome_log", "LoanAmount_log", "EMI", "EMI_to_Income"]
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
INPUT_FEATURES = CATEGORICAL_FEATURES + RAW_NUMERIC_FEATURES

MODEL_TYPES = ["random_forest", "gradient_boosting", "logistic_regression"]
RANDOM_STATE = 42


def _clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw input columns. Stateless: learns nothing from the data."""
    df = df.copy()
    for col in INPUT_FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    # "3+" -> 3. Numbers and numeric strings ("1" or 1) are both accepted.
    df["Dependents"] = pd.to_numeric(
        df["Dependents"].astype("string").str.replace("+", "", regex=False),
        errors="coerce")
    for col in RAW_NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df[INPUT_FEATURES]


def _add_engineered_features(X: np.ndarray) -> np.ndarray:
    """Add domain features to the imputed numeric columns (same order as RAW_NUMERIC_FEATURES)."""
    applicant, coapplicant = X[:, 1], X[:, 2]
    loan_amount, term = X[:, 3], X[:, 4]
    total_income = applicant + coapplicant
    # LoanAmount is in thousands; EMI = approximate monthly installment
    emi = loan_amount / np.where(term > 0, term, 360)
    extra = np.column_stack([
        np.log1p(total_income),
        np.log1p(loan_amount),
        emi,
        emi * 1000 / np.where(total_income > 0, total_income, 1),
    ])
    return np.hstack([X, extra])


def _engineered_feature_names(transformer, input_features):
    return np.array(list(input_features) + ENGINEERED_FEATURES, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("engineer", FunctionTransformer(_add_engineered_features,
                                          feature_names_out=_engineered_feature_names)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, RAW_NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def _model_and_grid(model_type: str):
    if model_type == "random_forest":
        return RandomForestClassifier(random_state=RANDOM_STATE), {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 5, 10],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__class_weight": [None, "balanced"],
        }
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE), {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [2, 3],
        }
    if model_type == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), {
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__class_weight": [None, "balanced"],
        }
    raise ValueError(f"Unsupported model type: {model_type}. Choose from {MODEL_TYPES}")


def load_dataset(path="loan.csv"):
    """Return (X, y) with y = 1 for approved ("Y") and 0 for rejected ("N")."""
    df = pd.read_csv(path)
    y = (df[TARGET] == "Y").astype(int)
    X = _clean_inputs(df.drop(columns=[TARGET, ID_COLUMN], errors="ignore"))
    return X, y


def split_dataset(X, y):
    """Stratified 80/20 split so both sets keep the approved/rejected ratio."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def evaluate(pipeline, X_test, y_test) -> dict:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


class LoanPredictor:
    def __init__(self):
        self.pipeline = None
        self.model_type = None

    @property
    def model(self):
        """The fitted classifier inside the pipeline."""
        return None if self.pipeline is None else self.pipeline.named_steps["clf"]

    def fit(self, X_train, y_train, model_type="random_forest", scoring="f1"):
        """Tune hyperparameters with 5-fold stratified CV on the training data only."""
        clf, grid = _model_and_grid(model_type)
        pipeline = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        search = GridSearchCV(
            pipeline, grid, scoring=scoring, n_jobs=-1,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))
        search.fit(X_train, y_train)

        self.pipeline = search.best_estimator_
        self.model_type = model_type
        logger.info(f"{model_type}: best CV {scoring} = {search.best_score_:.4f} "
                    f"with {search.best_params_}")
        return {"cv_score": search.best_score_, "best_params": search.best_params_}

    def train(self, df, model_type="random_forest"):
        """Split a raw dataframe (like loan.csv), tune and fit the model, and return test metrics."""
        y = (df[TARGET] == "Y").astype(int) if df[TARGET].dtype == object else df[TARGET]
        X = _clean_inputs(df.drop(columns=[TARGET, ID_COLUMN], errors="ignore"))
        X_train, X_test, y_train, y_test = split_dataset(X, y)
        info = self.fit(X_train, y_train, model_type=model_type)
        metrics = evaluate(self.pipeline, X_test, y_test)
        logger.info("Test metrics: " + ", ".join(
            f"{k}={v:.4f}" for k, v in metrics.items() if k != "confusion_matrix"))
        logger.info("\n" + classification_report(
            y_test, self.pipeline.predict(X_test), target_names=["Rejected", "Approved"]))
        return {**metrics, **info, "model": self.model}

    def predict(self, input_data):
        """Predict one application (dict) or many (DataFrame / list of dicts).

        Missing fields are imputed. Unknown categories are ignored. Loan_ID is optional.
        """
        if self.pipeline is None:
            raise ValueError("Model not trained yet. Call train() or load_model() first.")

        single = isinstance(input_data, dict)
        df = pd.DataFrame([input_data] if single else input_data)
        X = _clean_inputs(df.drop(columns=[ID_COLUMN, TARGET], errors="ignore"))

        probabilities = self.pipeline.predict_proba(X)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        results = [{
            "prediction": int(pred),
            "approval_probability": float(prob),
            "approval_status": "Approved" if pred == 1 else "Rejected",
        } for pred, prob in zip(predictions, probabilities)]
        return results[0] if single else results

    def save_model(self, model_path="loan_model.pkl"):
        if self.pipeline is None:
            raise ValueError("No trained model to save")
        joblib.dump({"pipeline": self.pipeline, "model_type": self.model_type}, model_path)
        logger.info(f"Model saved to {model_path}")

    def load_model(self, model_path="loan_model.pkl"):
        try:
            data = joblib.load(model_path)
            self.pipeline = data["pipeline"]
            self.model_type = data.get("model_type")
            logger.info(f"Model loaded from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False


def get_feature_importance(predictor) -> dict:
    """Feature importances (tree models) or absolute coefficients (logistic regression)."""
    if predictor.pipeline is None:
        return {}
    clf = predictor.model
    names = predictor.pipeline.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        values = np.abs(clf.coef_[0])
    else:
        return {}
    order = np.argsort(values)[::-1]
    return {names[i]: float(values[i]) for i in order}


def train_best_model(data_path="loan.csv", model_path="loan_model.pkl",
                     metrics_path="metrics.json"):
    """Tune all model types, pick the best by cross-validated F1 and report it on the test set.

    The test set is used only for the final report, never to choose the model.
    """
    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    results, candidates = {}, {}
    for model_type in MODEL_TYPES:
        predictor = LoanPredictor()
        info = predictor.fit(X_train, y_train, model_type=model_type)
        results[model_type] = {"cv_f1": info["cv_score"],
                               **evaluate(predictor.pipeline, X_test, y_test),
                               "best_params": info["best_params"]}
        candidates[model_type] = predictor

    best_type = max(results, key=lambda m: results[m]["cv_f1"])
    best = candidates[best_type]
    logger.info(f"Best model by CV F1: {best_type}")

    baseline_acc = float(max(y_test.mean(), 1 - y_test.mean()))
    summary = {
        "best_model": best_type,
        "majority_class_baseline_accuracy": baseline_acc,
        "test_size": int(len(y_test)),
        "results": results,
        "top_features": dict(list(get_feature_importance(best).items())[:5]),
    }
    print_summary(summary)
    best.save_model(model_path)
    if metrics_path:
        Path(metrics_path).write_text(json.dumps(summary, indent=2, default=str))
        logger.info(f"Metrics written to {metrics_path}")
    return best


def print_summary(summary):
    print(f"\n{'Model':22s} {'CV F1':>6s} {'Acc':>6s} {'BalAcc':>6s} {'Prec':>6s} "
          f"{'Recall':>6s} {'F1':>6s} {'AUC':>6s}")
    for name, r in summary["results"].items():
        mark = " *" if name == summary["best_model"] else ""
        print(f"{name + mark:22s} {r['cv_f1']:6.3f} {r['accuracy']:6.3f} "
              f"{r['balanced_accuracy']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} "
              f"{r['f1']:6.3f} {r['roc_auc']:6.3f}")
    print(f"\nMajority-class baseline accuracy: {summary['majority_class_baseline_accuracy']:.3f}")
    print("Top features:", ", ".join(summary["top_features"]))


if __name__ == "__main__":
    # Import this file as the "model" module so the saved pipeline references
    # model._add_engineered_features (importable later), not __main__.
    import model
    model.train_best_model()
