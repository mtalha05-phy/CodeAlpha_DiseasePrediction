import pandas as pd
import streamlit as st
from core import DISEASES, train

st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2.5rem; max-width: 1100px}
[data-testid="stMetric"] {background:#fff; border-left:4px solid #0B6E69; padding:.75rem 1rem}
h1 {letter-spacing:-.02em}
</style>""", unsafe_allow_html=True)

CHOICES = {
    "sex": ("Sex", {"Female": 0, "Male": 1}),
    "chest_pain_type": ("Chest pain type", {"Typical angina": 1, "Atypical angina": 2,
                                            "Non-anginal pain": 3, "No symptoms": 4}),
    "fasting_blood_sugar": ("Fasting blood sugar above 120 mg/dL", {"No": 0, "Yes": 1}),
    "resting_ecg": ("Resting ECG", {"Normal": 0, "ST-T abnormality": 1,
                                    "Left ventricular hypertrophy": 2}),
    "exercise_angina": ("Chest pain during exercise", {"No": 0, "Yes": 1}),
    "st_slope": ("ST segment slope", {"Upward": 1, "Flat": 2, "Downward": 3}),
}
LABELS = {"age": "Age (years)", "resting_bp_s": "Resting blood pressure (mm Hg)",
          "cholesterol": "Cholesterol (mg/dL)", "max_heart_rate": "Maximum heart rate",
          "oldpeak": "ST depression (oldpeak)", "Glucose": "Glucose, 2-hour test (mg/dL)",
          "Blood pressure": "Diastolic blood pressure (mm Hg)",
          "Skin thickness": "Triceps skin fold (mm)", "Insulin": "Insulin, 2-hour (µU/mL)",
          "BMI": "BMI (kg/m²)", "Age": "Age (years)"}


@st.cache_resource(show_spinner="Training four models...")
def get(disease):
    return train(disease)


st.title("Disease prediction")
st.caption("Estimates disease risk from patient data. An educational project, not a medical "
           "diagnosis: ask a doctor about any health concern.")
disease = st.sidebar.radio("Condition", DISEASES)
r = get(disease)
X = r["X"]
st.sidebar.write(f"Model in use: {r['best']}")
st.sidebar.write(f"Patient records: {r['rows']}")
if disease == "Diabetes":
    st.sidebar.info("This data covers only women of Pima heritage aged 21 and over.")

predict_tab, score_tab = st.tabs(["Predict", "Model performance"])
with predict_tab:
    st.write("Fields start at typical values from the dataset. Replace them with the patient's.")
    with st.form(disease):
        cols, values = st.columns(3), {}
        for i, name in enumerate(X.columns):
            col, s = cols[i % 3], X[name].dropna()
            if name in CHOICES:
                label, options = CHOICES[name]
                values[name] = options[col.selectbox(label, list(options))]
            else:
                values[name] = col.number_input(
                    LABELS.get(name, name.capitalize()), float(s.min()), float(s.max()),
                    float(s.median()),
                    format="%.5f" if s.max() < 1 else "%.3f" if s.max() < 10 else "%.1f",
                    key=f"{disease}-{name}")
        submitted = st.form_submit_button("Predict risk", type="primary")
    if submitted:
        p = float(r["model"].predict_proba(pd.DataFrame([values]))[0, 1])
        what = "malignant tumour" if disease == "Breast cancer" else disease.lower()
        st.metric(f"Estimated probability of {what}", f"{p:.0%}")
        st.progress(p)
        if p >= 0.5:
            st.error("The model places this patient in the positive group. Confirm with a doctor.")
        else:
            st.success("The model places this patient in the negative group. This does not "
                       "rule out disease.")

with score_tab:
    st.write("The model was chosen by 5-fold cross-validation on 80% of the data. The other "
             "columns come from the remaining 20%, which it did not train on.")
    st.dataframe(r["scores"], hide_index=True)
    st.bar_chart(r["scores"].set_index("Model")[["Recall", "F1", "Test ROC-AUC"]], stack=False)
    st.subheader(f"Confusion matrix for {r['best']}")
    st.table(pd.DataFrame(r["confusion"], ["Actually negative", "Actually positive"],
                          ["Predicted negative", "Predicted positive"]))
