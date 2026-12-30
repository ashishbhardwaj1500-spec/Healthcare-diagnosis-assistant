import json, random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "DataSet"
TRAVEL = "E_204"
NO_TRAVEL = "V_10"
AGE_GROUPS = [(4, "0_4"), (14, "5_14"), (29, "15_29"), (44, "30_44"),
              (59, "45_59"), (74, "60_74"), (200, "75_plus")]
DISCLAIMER = ("Educational demo trained on synthetic patients. It is not a medical "
              "diagnosis. Always consult a qualified doctor.")


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model.pkl"), joblib.load(BASE_DIR / "encoder.pkl")


@st.cache_data
def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name):
    return pd.read_csv(DATA / name)


def parse(text):
    return [t for t in text[1:-1].replace("'", "").split(", ") if t]


def question_of(token):
    return token.split("_@_")[0]


def question_text(q):
    return load_json("release_evidences.json").get(q, {}).get("question_en", q)


def answer_text(q, value):
    meanings = load_json("release_evidences.json").get(q, {}).get("value_meaning", {})
    text = meanings.get(str(value), {}).get("en", str(value))
    return {"N": "No", "Y": "Yes"}.get(text, text)


def describe(token):
    q, _, value = token.partition("_@_")
    return f"{question_text(q)} → {answer_text(q, value) if value else 'Yes'}"


def predict_top3(age, sex, tokens):
    """Return [(condition, probability)] or None when there are no symptoms."""
    model, encoder = load_model()
    known = set(encoder.classes_)
    tokens = [t for t in tokens if t in known]     # unknown codes are ignored
    if not any(question_of(t) != TRAVEL for t in tokens):
        return None
    group = next(label for top, label in AGE_GROUPS if age <= top)
    row = encoder.transform([tokens + [f"SEX_{sex}", f"AGE_{group}"]]).astype(np.float64)
    proba = model.predict_proba(row)[0]
    return [(str(model.classes_[i]), float(proba[i])) for i in np.argsort(-proba)[:3]]


def contributions(age, sex, tokens, condition):
    """Remove one question at a time and measure how the model's log-odds change."""
    model, encoder = load_model()
    group = next(label for top, label in AGE_GROUPS if age <= top)
    base = [f"SEX_{sex}", f"AGE_{group}"]
    questions = sorted({question_of(t) for t in tokens} - {TRAVEL})
    rows = [tokens + base] + [[t for t in tokens if question_of(t) != q] + base
                              for q in questions]
    X = encoder.transform(rows).astype(np.float64)
    p = model.predict_proba(X)[:, list(model.classes_).index(condition)]
    p = np.clip(p, 1e-12, 1 - 1e-12)
    odds = np.log(p / (1 - p))
    table = pd.DataFrame({"Symptom": [question_text(q) for q in questions],
                          "Support": (odds[0] - odds[1:]).round(2)})
    return table[table.Support > 0].sort_values("Support", ascending=False).head(8)


def show_top3(top3):
    for rank, (name, p) in enumerate(top3, 1):
        st.progress(min(p, 1.0), text=f"{rank}. {name}: {p:.1%}")


def overview():
    st.title("AI-Powered Healthcare Diagnosis Assistant")
    st.write("Select symptoms and see the three most likely of 49 conditions.")
    st.warning(DISCLAIMER)
    results = load_csv("model_results.csv")
    best = results[(results.model == "Logistic Regression") & (results.split == "Test")
                   & (results.input == "Hidden")].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Top-1 accuracy", f"{best.top1:.1%}")
    b.metric("Top-3 accuracy", f"{best.top3:.1%}")
    c.metric("Macro F1", f"{best.macro_f1:.3f}")
    st.caption("Logistic Regression on test patients with some evidences hidden.")
    st.markdown("Data: DDXPlus (Fansi Tchango et al., 2022), CC BY 4.0, synthetic patients.")


def exploration():
    st.title("Data Exploration")
    df = load_csv("sample_patients.csv")
    st.caption(f"A random sample of {len(df):,} training patients.")
    counts = df.PATHOLOGY.value_counts().sort_values()
    st.plotly_chart(px.bar(x=counts.values, y=counts.index, orientation="h", height=900,
                           title="Patients per condition",
                           labels={"x": "Patients", "y": ""}))
    st.plotly_chart(px.histogram(df, x="AGE", nbins=22, title="Age"))
    st.plotly_chart(px.pie(df, names="SEX", title="Sex"))
    evidences = load_json("release_evidences.json")
    seen = []
    for text in df.EVIDENCES:
        asked = set()
        for t in parse(text):
            q, _, value = t.partition("_@_")
            if not value or value != str(evidences[q]["default_value"]):
                asked.add(q)
        seen += asked
    top = pd.Series(seen).value_counts().head(15).sort_values()
    st.plotly_chart(px.bar(x=top.values / len(df), y=[question_text(q) for q in top.index],
                           orientation="h", height=600, title="Most reported items",
                           labels={"x": "Share of patients", "y": ""}))


def prediction():
    st.title("Prediction")
    st.warning(DISCLAIMER)
    evidences = load_json("release_evidences.json")
    a, b, c = st.columns(3)
    age = a.number_input("Age", 0, 110, 30)
    sex = b.radio("Sex", ["M", "F"], horizontal=True,
                  format_func={"M": "Male", "F": "Female"}.get)
    countries = evidences[TRAVEL]["possible-values"]
    travel = c.selectbox("Recent travel outside the country", countries,
                         index=countries.index(NO_TRAVEL),
                         format_func=lambda v: answer_text(TRAVEL, v))
    chosen = st.multiselect("Search and select symptoms or history",
                            [q for q in evidences if q != TRAVEL],
                            format_func=question_text)
    tokens = [f"{TRAVEL}_@_{travel}"]
    for q in chosen:
        info = evidences[q]
        parent = info["code_question"]
        if parent != q and parent not in chosen and evidences[parent]["data_type"] == "B":
            tokens.append(parent)          # a follow-up implies its main symptom
        if info["data_type"] == "B":
            tokens.append(q)
            continue
        options = info["possible-values"]
        label = lambda v, q=q: answer_text(q, v)
        if info["data_type"] == "M":
            values = st.multiselect(info["question_en"], options, format_func=label, key=q)
        else:
            value = st.selectbox(info["question_en"], options, index=None,
                                 format_func=label, key=q)
            values = [] if value is None else [value]
        tokens += [f"{q}_@_{v}" for v in values]
    tokens = list(dict.fromkeys(tokens))

    top3 = predict_top3(age, sex, tokens)
    if top3 is None:
        st.info("Please select at least one symptom and answer it.")
        return
    st.subheader("Top 3 possible conditions")
    show_top3(top3)
    conditions = load_json("release_conditions.json")
    urgent = [n for n, p in top3 if p >= 0.05 and conditions[n]["severity"] <= 2]
    if urgent:
        st.error(f"Urgent care warning: {', '.join(urgent)} can be serious. "
                 "See a doctor now or call emergency services (112 in India).")
    st.caption("Severe chest pain, trouble breathing or fainting always need emergency care.")
    st.subheader(f"Symptoms supporting {top3[0][0]}")
    st.dataframe(contributions(age, sex, tokens, top3[0][0]), hide_index=True, width="stretch")
    report = "\n".join(
        ["Healthcare Diagnosis Assistant - Report", f"Age: {age}   Sex: {sex}", "", "Answers:"]
        + [f"- {describe(t)}" for t in tokens] + ["", "Top 3:"]
        + [f"{i}. {n}: {p:.1%}" for i, (n, p) in enumerate(top3, 1)]
        + (["", "URGENT: see a doctor now."] if urgent else []) + ["", DISCLAIMER])
    st.download_button("Download report", report, "diagnosis_report.txt")


def comparison():
    st.title("Model Comparison")
    results = load_csv("model_results.csv")
    st.dataframe(results, hide_index=True, width="stretch")
    metric = st.selectbox("Metric", ["top1", "top3", "macro_f1"])
    st.plotly_chart(px.bar(results[results.split == "Test"], x="model", y=metric,
                           color="input", barmode="group"))
    detail = load_csv("per_condition.csv")
    a, b = st.columns(2)
    model = a.selectbox("Model", detail.model.unique(), index=2)
    inputs = b.selectbox("Input", ["Hidden", "Full"])
    rows = detail[(detail.model == model) & (detail["input"] == inputs)]
    st.dataframe(rows.drop(columns=["model", "input"]).sort_values("f1"),
                 hide_index=True, width="stretch")


def testing():
    st.title("Model Testing")
    st.write("Test patients were never used for training.")
    sample = load_csv("test_sample.csv")
    if st.button("Pick a random patient") or "patient" not in st.session_state:
        st.session_state.patient = random.randrange(len(sample))
    row = sample.iloc[st.session_state.patient]
    hidden = st.slider("Evidences to hide (%)", 0, 90, 50, 10)
    tokens = parse(row.EVIDENCES)
    questions = sorted({question_of(t) for t in tokens} - {TRAVEL})
    random.Random(st.session_state.patient).shuffle(questions)
    keep = max(1, round(len(questions) * (1 - hidden / 100)))
    visible = set(questions[:keep]) | {TRAVEL}
    shown = [t for t in tokens if question_of(t) in visible]
    st.write(f"Age {row.AGE}, sex {row.SEX}. Showing {keep} of {len(questions)} questions.")
    with st.expander("Evidences given to the model"):
        for t in shown:
            st.write("- " + describe(t))
    top3 = predict_top3(row.AGE, row.SEX, shown)
    if top3 is None:
        st.info("This patient has no symptoms to show.")
        return
    st.write(f"**Actual condition:** {row.PATHOLOGY}")
    show_top3(top3)
    names = [n for n, _ in top3]
    for label, ok in [("Top-1", names[0] == row.PATHOLOGY), ("Top-3", row.PATHOLOGY in names)]:
        (st.success if ok else st.error)(f"{label}: {'Correct' if ok else 'Wrong'}")


def main():
    st.set_page_config(page_title="Diagnosis Assistant", page_icon="🩺", layout="wide")
    pages = {"Overview": overview, "Data Exploration": exploration,
             "Prediction": prediction, "Model Comparison": comparison,
             "Model Testing": testing}
    pages[st.sidebar.radio("Go to", list(pages))]()


if __name__ == "__main__":
    main()
