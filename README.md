# Disease Prediction from Medical Data

CodeAlpha Machine Learning Internship, Task 4. By Muhammad Talha.

A web app that estimates the probability of diabetes, heart disease or breast cancer
from patient data. It compares Logistic Regression, SVM, Random Forest and XGBoost.

**Educational use only. This is not a medical diagnosis tool.**

## 🚀 Live Demo
[Launch Disease Prediction App](https://codealpha-disease-prediction.streamlit.app/)

## ✨ Features
- Prediction for three diseases.
- Four ML algorithms: Logistic Regression, SVM, Random Forest, and XGBoost.
- Interactive risk gauge and prediction explanations.
- Adjustable classification threshold.
- Batch CSV predictions and downloadable reports.

## 🛠️ Technologies
Python, Streamlit, Scikit-learn, XGBoost, Pandas, NumPy.
## Run
Needs Python 3.10 or newer (developed on 3.12).

    python -m venv venv
    venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

The first visit to each condition trains its models. `python core.py` prints all scores,
and `python -m pytest` runs the tests.

## Data
| Condition | Records | Source |
|---|---|---|
| Diabetes | 768 | Pima Indians Diabetes (NIDDK), copy from github.com/jbrownlee/Datasets |
| Heart disease | 918 | Combined Cleveland, Hungarian, Swiss, Long Beach and Statlog data, copy from github.com/rikhuijzer/heart-disease-dataset, duplicates removed |
| Breast cancer | 569 | Wisconsin Diagnostic (UCI), bundled with scikit-learn |

## Method
- Impossible zeros are treated as missing and filled with the training median.
- Features are standardised inside a pipeline, so test data does not leak into training.
- 80/20 stratified split. The model is chosen by 5-fold cross-validated ROC-AUC on the
  training part only.

## Results on the held-out 20%
| Condition | Selected model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Diabetes | Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |
| Heart disease | Random Forest | 0.870 | 0.875 | 0.892 | 0.883 | 0.923 |
| Breast cancer | Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |

## Limitations
- The diabetes model finds only half of the positive test cases at the 0.5 threshold.
- The diabetes data covers only women of Pima heritage aged 21 and over.
- The datasets are small and the models are not clinically validated.
