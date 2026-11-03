# Loan Prediction

[![tests](https://github.com/abdallahelarabyy/Loan_prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/abdallahelarabyy/Loan_prediction/actions/workflows/tests.yml)

A machine learning model that predicts whether a loan application will be approved from details such as income, loan amount and credit history. It compares **Random Forest**, **Gradient Boosting** and **Logistic Regression**, tunes each with cross-validation, and includes a **Streamlit web app** for interactive predictions.

## Results

These are scores on a stratified held-out test set: 20% of the 614 applications, 123 rows. The test set is used only for this final report. Hyperparameters and the final model were chosen with 5-fold stratified cross-validation on the training set.

| Model | CV F1 | Accuracy | Balanced Acc. | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** (selected) | **0.870** | 0.854 | 0.770 | 0.832 | 0.988 | 0.903 | 0.837 |
| Gradient Boosting | 0.868 | 0.862 | 0.784 | 0.840 | 0.988 | 0.908 | 0.789 |
| Logistic Regression | 0.869 | 0.862 | 0.784 | 0.840 | 0.988 | 0.908 | 0.864 |

- **Baseline:** always predicting "approved" scores 69.1% accuracy. The models reach 85–86%.
- **Top features:** `Credit_History` is by far the strongest signal, followed by total income (log), installment-to-income ratio, applicant income and monthly installment.
- **Main limitation:** the models catch almost every approval (recall 0.99) but correctly reject only 21–22 of the 38 rejected applications. Credit history alone explains most decisions in this dataset, so the remaining rejections are hard to separate.

`python model.py` regenerates these numbers and writes them to `metrics.json`.

## How It Works

All the steps that learn from the data are in one scikit-learn `Pipeline`:

1. **Cleaning:** `Loan_ID` is dropped because it is an identifier, not a feature. `Dependents` values such as `"3+"` become numbers.
2. **Imputation:** missing numbers are filled with the median and missing categories with `"Unknown"`.
3. **Feature engineering:**
   - `TotalIncome_log` = log(applicant + co-applicant income)
   - `LoanAmount_log`
   - `EMI` = loan amount / term, the approximate monthly installment
   - `EMI_to_Income` = installment as a share of income
4. **Encoding and scaling:** categories are one-hot encoded (unseen values are ignored) and numbers are standardized.
5. **Model:** a grid search over each algorithm's hyperparameters, including `class_weight="balanced"` where supported.

The pipeline is fit on the training split only, so nothing from the test set leaks into training. The saved model applies exactly the same steps to new applications.

## Data

`loan.csv` holds 614 historical applications, 422 approved and 192 rejected.

| Column | Description |
| --- | --- |
| Loan_ID | Unique identifier (not used as a feature) |
| Gender, Married, Education, Self_Employed | Applicant details |
| Dependents | Number of dependents (0, 1, 2, 3+) |
| ApplicantIncome, CoapplicantIncome | Monthly income |
| LoanAmount | Loan amount, in thousands |
| Loan_Amount_Term | Term in months |
| Credit_History | 1 = meets credit guidelines, 0 = does not |
| Property_Area | Urban, Semiurban or Rural |
| Loan_Status | Target: Y = approved, N = rejected |

## Getting Started

```bash
pip install -r requirements.txt

python model.py          # tune all models, print the comparison, save loan_model.pkl + metrics.json
streamlit run app.py     # interactive web app (trains the model on first run if needed)
pytest                   # run the tests
```

### Using the model in Python

```python
from model import LoanPredictor

predictor = LoanPredictor()
predictor.load_model("loan_model.pkl")

result = predictor.predict({
    "Gender": "Male",
    "Married": "Yes",
    "Dependents": 1,
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 5000,
    "CoapplicantIncome": 1500,
    "LoanAmount": 120,
    "Loan_Amount_Term": 360,
    "Credit_History": 1.0,
    "Property_Area": "Urban",
})
print(result)
# {'prediction': 1, 'approval_probability': 0.76, 'approval_status': 'Approved'}
```

`predict()` also accepts a DataFrame or a list of dicts for batch predictions. Missing fields are imputed automatically.

## Project Structure

```
├── loan.csv                    # Dataset (614 applications)
├── data_preprocessing.ipynb    # Exploratory data analysis notebook
├── model.py                    # Pipeline, training, model selection, prediction
├── app.py                      # Streamlit web app
├── metrics.json                # Latest evaluation results
├── tests/test_model.py         # Pytest suite (runs on GitHub Actions)
└── requirements.txt
```
