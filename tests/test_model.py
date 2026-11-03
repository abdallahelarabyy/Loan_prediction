import logging
from pathlib import Path

import pandas as pd
import pytest

from model import (ID_COLUMN, LoanPredictor, get_feature_importance,
                   load_dataset, split_dataset)

logging.disable(logging.CRITICAL)
DATA = Path(__file__).resolve().parent.parent / "loan.csv"

EXAMPLE = {
    "Gender": "Male", "Married": "Yes", "Dependents": 1, "Education": "Graduate",
    "Self_Employed": "No", "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
    "LoanAmount": 120, "Loan_Amount_Term": 360, "Credit_History": 1.0,
    "Property_Area": "Urban",
}


@pytest.fixture(scope="module")
def predictor():
    X, y = load_dataset(DATA)
    X_train, _, y_train, _ = split_dataset(X, y)
    p = LoanPredictor()
    p.fit(X_train, y_train, model_type="logistic_regression")
    return p


def test_loan_id_is_not_a_feature():
    X, _ = load_dataset(DATA)
    assert ID_COLUMN not in X.columns


def test_split_is_stratified():
    X, y = load_dataset(DATA)
    _, _, y_train, y_test = split_dataset(X, y)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_predict_single_dict(predictor):
    result = predictor.predict(EXAMPLE)
    assert result["approval_status"] in {"Approved", "Rejected"}
    assert 0.0 <= result["approval_probability"] <= 1.0


def test_prediction_ignores_loan_id(predictor):
    a = predictor.predict({**EXAMPLE, "Loan_ID": "LP001002"})
    b = predictor.predict({**EXAMPLE, "Loan_ID": "LP999999"})
    assert a == b == predictor.predict(EXAMPLE)


def test_dependents_formats_are_equivalent(predictor):
    assert predictor.predict({**EXAMPLE, "Dependents": 1}) == \
        predictor.predict({**EXAMPLE, "Dependents": "1"})
    predictor.predict({**EXAMPLE, "Dependents": "3+"})


def test_missing_fields_and_unknown_categories(predictor):
    result = predictor.predict({"ApplicantIncome": 3000, "Gender": "Other"})
    assert result["approval_status"] in {"Approved", "Rejected"}


def test_bad_credit_history_lowers_approval(predictor):
    good = predictor.predict({**EXAMPLE, "Credit_History": 1.0})
    bad = predictor.predict({**EXAMPLE, "Credit_History": 0.0})
    assert bad["approval_probability"] < good["approval_probability"]


def test_batch_prediction(predictor):
    df = pd.read_csv(DATA).head(5)
    results = predictor.predict(df)
    assert len(results) == 5


def test_save_and_load_roundtrip(predictor, tmp_path):
    path = tmp_path / "model.pkl"
    predictor.save_model(path)
    loaded = LoanPredictor()
    assert loaded.load_model(path)
    assert loaded.predict(EXAMPLE) == predictor.predict(EXAMPLE)


def test_feature_importance_names(predictor):
    importance = get_feature_importance(predictor)
    assert "Credit_History" in importance
    assert ID_COLUMN not in importance
