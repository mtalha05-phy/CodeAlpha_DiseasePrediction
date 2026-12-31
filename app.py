import math

import numpy as np
import pandas as pd
import streamlit as st

from core import DISEASES, train

st.set_page_config(page_title="Disease Risk Studio", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 3.5rem; max-width: 1250px}
.banner {background:linear-gradient(110deg,#083d3a,#0b6e69); color:#fff; border-radius:14px;
         padding:1.4rem 1.8rem; margin-bottom:1rem}
.banner h1 {color:#fff; margin:0; padding:0; font-size:2rem}
.banner p {margin:.3rem 0 0; opacity:.9}
.bar {height:9px; border-radius:5px; margin:2px 0 10px}
</style>""", unsafe_allow_html=True)

CHOICES = {
    "sex": ("Sex", {"Female": 0, "Male": 1}),
    "chest_pain_type": ("Chest pain type", {"Typical angina": 1, "Atypical angina": 2,
                                            "Non-anginal pain": 3, "No symptoms": 4}),
    "fasting_blood_sugar": ("Fasting sugar above 120 mg/dL", {"No": 0, "Yes": 1}),
    "resting_ecg": ("Resting ECG", {"Normal": 0, "ST-T abnormality": 1,
                                    "Left ventricular hypertrophy": 2}),
    "exercise_angina": ("Chest pain during exercise", {"No": 0, "Yes": 1}),
    "st_slope": ("ST segment slope", {"Upward": 1, "Flat": 2, "Downward": 3}),
}
LABELS = {"age": "Age (years)", "resting_bp_s": "Resting blood pressure (mm Hg)",
          "cholesterol": "Cholesterol (mg/dL)", "max_heart_rate": "Maximum heart rate",
          "oldpeak": "ST depression (oldpeak)", "Glucose": "Glucose, 2-hour (mg/dL)",
          "Blood pressure": "Diastolic pressure (mm Hg)",
          "Skin thickness": "Triceps skin fold (mm)", "Insulin": "Insulin, 2-hour (µU/mL)",
          "BMI": "BMI (kg/m²)", "Age": "Age (years)"}


@st.cache_resource(show_spinner="Training four models...")
def get(disease):
    return train(disease)


def label_of(name):
    return CHOICES[name][0] if name in CHOICES else LABELS.get(name, name.capitalize())


def number(col, name, series, key):
    """Number box whose step is large enough to show in the displayed value."""
    s = series.dropna()
    if (s % 1 == 0).all():
        return col.number_input(label_of(name), int(s.min()), int(s.max()),
                                int(s.median()), step=1, key=key)
    exp = math.floor(math.log10((s.max() - s.min()) / 50))
    return col.number_input(label_of(name), float(s.min()), float(s.max()), float(s.median()),
                            step=10.0 ** exp, format=f"%.{max(1 - exp, 1)}f", key=key)


def gauge(p, threshold):
    colour = "#c0392b" if p >= threshold else "#d68910" if p >= threshold / 2 else "#1e8449"
    arc = "M20 110 A90 90 0 0 1 200 110"
    return (f'<svg viewBox="0 0 220 130" width="100%" role="img" aria-label="Risk {p:.0%}">'
            f'<path d="{arc}" fill="none" stroke="#dde6e5" stroke-width="18"/>'
            f'<path d="{arc}" fill="none" stroke="{colour}" stroke-width="18" '
            f'pathLength="100" stroke-dasharray="{p * 100} 100"/>'
            f'<text x="110" y="108" text-anchor="middle" font-size="34" font-weight="700" '
            f'fill="{colour}">{p:.0%}</text></svg>')


st.markdown('<div class="banner"><h1>Disease Risk Studio</h1><p>Live risk estimates with '
            'explanations. For education only, not a medical diagnosis.</p></div>',
            unsafe_allow_html=True)

with st.sidebar:
    disease = st.radio("Condition", DISEASES)
    threshold = st.slider("Alert threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower values catch more cases but raise more false alarms.")
    if st.button("Reset patient values"):
        st.session_state.round = st.session_state.get("round", 0) + 1
r = get(disease)
X, model = r["X"], r["model"]
st.sidebar.caption(f"{r['best']}, trained from {r['rows']} patient records.")
if disease == "Diabetes":
    st.sidebar.info("This data covers only women of Pima heritage aged 21 and over.")

predict_tab, batch_tab, score_tab = st.tabs(["Patient", "Batch prediction", "Model quality"])

with predict_tab:
    left, right = st.columns([2, 1], gap="large")
    values = {}
    with left:
        if disease == "Breast cancer":
            groups = list(zip(st.tabs(["Mean", "Standard error", "Worst"]),
                              [X.columns[:10], X.columns[10:20], X.columns[20:]]))
        else:
            groups = [(st.container(border=True), X.columns)]
        for box, names in groups:
            cols = box.columns(2)
            for i, name in enumerate(names):
                col = cols[i % 2]
                key = f"{disease}-{name}-{st.session_state.get('round', 0)}"
                if name in CHOICES:
                    options = CHOICES[name][1]
                    values[name] = options[col.selectbox(label_of(name), list(options), key=key)]
                else:
                    values[name] = number(col, name, X[name], key)
    row = pd.DataFrame([values])
    p = float(model.predict_proba(row)[0, 1])
    with right.container(border=True):
        st.subheader("Estimated risk")
        st.markdown(gauge(p, threshold), unsafe_allow_html=True)
        if p >= threshold:
            st.error("Above the alert threshold. Please see a doctor to confirm.")
        else:
            st.success("Below the alert threshold. This does not rule out disease.")
        # effect of each value: compare with the same patient at the dataset median
        swaps = pd.concat([row] * len(X.columns), ignore_index=True).astype(float)
        for i, name in enumerate(X.columns):
            swaps.loc[i, name] = X[name].median()
        effect = pd.Series(p - model.predict_proba(swaps)[:, 1], index=X.columns)
        top = effect[effect.abs() >= 0.005].sort_values(key=abs, ascending=False).head(5)
        st.write("**What moves this estimate**")
        if top.empty:
            st.caption("All values are close to typical.")
        for name, d in top.items():
            colour = "#c0392b" if d > 0 else "#1e8449"
            st.markdown(f'{label_of(name)}: {d * 100:+.0f} points<div class="bar" style="width:'
                        f'{min(abs(d) * 200, 100):.0f}%;background:{colour}"></div>',
                        unsafe_allow_html=True)
        st.caption("Compared with a typical value. This describes the model, not cause.")
        report = "\n".join([f"{disease} risk estimate: {p:.0%}",
                            f"Alert threshold: {threshold:.0%}", f"Model: {r['best']}", ""]
                           + [f"{label_of(k)}: {v}" for k, v in values.items()]
                           + ["", "Educational estimate only, not a medical diagnosis."])
        st.download_button("Download report", report, "risk_report.txt")

with batch_tab:
    st.write("Score many patients at once. Fill the template and upload it. Choice fields use "
             "the same number codes as the training data; blank cells are filled in.")
    st.download_button("Download CSV template", X.head(3).to_csv(index=False),
                       "template.csv", "text/csv")
    file = st.file_uploader("Patient CSV", type="csv", key=f"csv-{disease}")
    if file:
        try:
            data = pd.read_csv(file)
            clean = data[list(X.columns)].apply(pd.to_numeric)
            data["risk"] = model.predict_proba(clean)[:, 1].round(3)
            data["alert"] = np.where(data["risk"] >= threshold, "Yes", "No")
            st.dataframe(data, hide_index=True)
            st.download_button("Download results", data.to_csv(index=False),
                               "results.csv", "text/csv")
        except (KeyError, ValueError):
            st.error("Could not read this file. Use the template's column names and numbers only.")

with score_tab:
    flag, truth = r["prob"] >= threshold, r["y_test"] == 1
    a, b, c = st.columns(3)
    a.metric("Cases caught", f"{flag[truth].mean():.0%}")
    b.metric("False alarms", f"{flag[~truth].mean():.0%}")
    c.metric("Correct overall", f"{(flag == truth).mean():.0%}")
    st.caption("On the 20% test set, at your alert threshold.")
    st.dataframe(r["scores"], hide_index=True)
    st.bar_chart(r["scores"].set_index("Model")[["Recall", "F1", "Test ROC-AUC"]], stack=False)
