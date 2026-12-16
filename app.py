import os

# Keep BLAS thread pools small on memory-limited machines.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

from base64 import b64encode
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "ai4i_failure_pipeline.joblib"
DATA_PATH = ROOT / "ai4i2020.csv"
LOGO_PATH = ROOT / "assets" / "machina_mark.svg"

st.set_page_config(page_title="Machina | Machine Learning", page_icon="⚙️", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --canvas:#0c151d; --surface:#121f29; --surface-2:#172833; --line:#263944; --text:#f2f5f3; --muted:#9cabb1; --teal:#57d6bd; --orange:#ffad62; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 82% -15%,rgba(87,214,189,.10),transparent 36%),var(--canvas); color:var(--text); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { display:none; }
.block-container { max-width:1250px; padding:1.5rem 2.4rem 2rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; color:var(--text); letter-spacing:-.035em; }
.brandbar { display:flex; align-items:center; gap:13px; margin:0 0 1.6rem; }
.brandbar img { width:48px; height:48px; }
.brand-name { font:700 1.12rem 'Space Grotesk',sans-serif; letter-spacing:.06em; color:#f3f6f5; }
.brand-sub { color:var(--muted); font-size:.73rem; letter-spacing:.12em; text-transform:uppercase; margin-top:2px; }
.hero { padding:1rem 0 1.35rem; border-bottom:1px solid var(--line); margin-bottom:1.55rem; }
.kicker { color:var(--teal); font-size:.72rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
.hero h1 { font-size:clamp(2rem,4vw,3rem); margin:.35rem 0 .3rem; }
.hero p { color:#b0bdc1; font-size:1rem; margin:0; }
.section-title { font:600 1.18rem 'Space Grotesk',sans-serif; margin:.15rem 0 .25rem; }
.helper { color:var(--muted); font-size:.86rem; line-height:1.5; margin-bottom:1rem; }
[data-testid="stForm"] { background:linear-gradient(145deg,#14242e,#111e28); border:1px solid var(--line); border-radius:18px; padding:1.3rem 1.35rem 1rem; }
[data-testid="stForm"] label { color:#dfe7e6; font-weight:500; }
[data-testid="stNumberInput"] input { background:#0e1b24; border-color:#30444d; border-radius:9px; }
[data-testid="stSelectbox"] > div > div { background:#0e1b24; border-color:#30444d; border-radius:9px; }
.stButton > button[kind="primary"] { background:linear-gradient(100deg,#46cbb2,#6ad8c1); color:#09201d; border:0; border-radius:10px; min-height:2.85rem; font-weight:700; }
.stButton > button[kind="primary"]:hover { filter:brightness(1.07); border:0; }
.result-card { background:linear-gradient(150deg,#152833,#12212a); border:1px solid var(--line); border-radius:18px; padding:1.45rem; min-height:300px; }
.result-eyebrow { font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.result-title { font:600 1.5rem 'Space Grotesk',sans-serif; margin:.45rem 0 .4rem; color:var(--text); }
.result-copy { font-size:.9rem; line-height:1.55; color:#aebbc0; }
.status-chip { display:inline-flex; align-items:center; gap:8px; border-radius:999px; padding:7px 11px; margin-top:.7rem; font-size:.78rem; font-weight:700; }
.score-ring { width:184px; height:184px; border-radius:50%; margin:1.4rem auto 1rem; display:grid; place-items:center; background:conic-gradient(var(--ring-color) calc(var(--score) * 1%),#273941 0); position:relative; }
.score-ring:before { content:''; position:absolute; inset:10px; border-radius:50%; background:#13232d; }
.score-inner { position:relative; text-align:center; }
.score-number { color:#f3f7f5; font:700 2.35rem 'Space Grotesk',sans-serif; }
.score-caption { color:#a7b5b8; font-size:.7rem; text-transform:uppercase; letter-spacing:.12em; margin-top:2px; }
.placeholder-mark { display:grid; place-items:center; height:170px; font-size:3.5rem; color:#40555e; }
.smallprint { color:#839399; font-size:.76rem; line-height:1.45; }
[data-testid="stExpander"] { background:#111f29; border:1px solid var(--line); border-radius:12px; }
[data-testid="stAlert"] { border-radius:10px; }
hr { border-color:var(--line); }
footer { visibility:hidden; }
@media(max-width:800px) { .block-container{padding:1rem 1rem 2rem}.brandbar{margin-bottom:1rem}.hero{padding-top:.4rem} }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_artifact():
    if not ARTIFACT_PATH.exists():
        return None
    return joblib.load(ARTIFACT_PATH)

@st.cache_data(show_spinner=False)
def load_defaults(path: str, columns: tuple[str, ...]):
    sample = pd.read_csv(path, usecols=list(columns))
    return {column: float(sample[column].median()) for column in columns}

artifact = load_artifact()
if artifact is None:
    st.error("Model file is missing. From this folder, run `python train_model.py` once, then start the app with `python -m streamlit run app.py`.")
    st.stop()

model = artifact["pipeline"]
meta = artifact["metadata"]

# Fill in display metadata when loading artifacts created by an earlier project version.
if "numeric_features" not in meta:
    meta["numeric_features"] = [name for name in meta["features"] if name != "Type"]
if "categorical_features" not in meta:
    meta["categorical_features"] = [name for name in meta["features"] if name == "Type"]
if DATA_PATH.exists():
    training_data = pd.read_csv(DATA_PATH)
    reference_type = str(training_data["Type"].mode().iloc[0]).strip().upper()
    if "feature_ranges" not in meta:
        meta["feature_ranges"] = {
            name: [float(training_data[name].min()), float(training_data[name].max())]
            for name in meta["numeric_features"]
        }
    if "type_values" not in meta:
        meta["type_values"] = sorted(training_data["Type"].dropna().astype(str).str.strip().str.upper().unique().tolist())
    defaults = load_defaults(str(DATA_PATH), tuple(meta["numeric_features"]))
else:
    reference_type = meta.get("reference_type", "L")
    meta.setdefault("feature_ranges", {})
    meta.setdefault("type_values", ["L", "M", "H"])
    defaults = {}
    for name in meta["numeric_features"]:
        low, high = meta["feature_ranges"].get(name, [0.0, 1.0])
        defaults[name] = (low + high) / 2
bounds = meta["feature_ranges"]
for name, (low, high) in bounds.items():
    defaults.setdefault(name, (low + high) / 2)
meta.setdefault("threshold_example", 0.5)

logo_data = b64encode(LOGO_PATH.read_bytes()).decode("ascii") if LOGO_PATH.exists() else ""
st.markdown(
f'''<div class="brandbar"><img src="data:image/svg+xml;base64,{logo_data}" alt="Machina ML logo"><div><div class="brand-name">MACHINA <span style="color:#57d6bd">ML</span></div><div class="brand-sub">Machine Learning · Predictive Maintenance</div></div></div>''',
unsafe_allow_html=True,
)
st.markdown('''<div class="hero"><div class="kicker">AI4I 2020 · Machine learning project</div><h1>Machine Failure Prediction</h1><p>Enter machine readings to receive a clear model assessment.</p></div>''', unsafe_allow_html=True)

left, right = st.columns([1.08, .92], gap="large")
with left:
    st.markdown('<div class="section-title">Machine readings</div>', unsafe_allow_html=True)
    st.markdown('<div class="helper">Use current sensor values. Fields start with typical values from the dataset.</div>', unsafe_allow_html=True)
    with st.form("prediction_form"):
        typ = st.selectbox("Product type", meta["type_values"])
        first, second = st.columns(2)
        fields = [
            ("Air temperature [K]", "Air temperature", "K"),
            ("Process temperature [K]", "Process temperature", "K"),
            ("Rotational speed [rpm]", "Rotational speed", "rpm"),
            ("Torque [Nm]", "Torque", "Nm"),
            ("Tool wear [min]", "Tool wear", "min"),
        ]
        values = {}
        for index, (column, title, unit) in enumerate(fields):
            low, high = bounds[column]
            step = 0.1 if "temperature" in column or "Torque" in column else 1.0
            with first if index % 2 == 0 else second:
                values[column] = st.number_input(
                    f"{title} · {unit}", min_value=float(low), max_value=float(high),
                    value=min(max(defaults[column], low), high), step=step,
                    help=f"Model training range: {low:.1f}–{high:.1f} {unit}",
                )
        with st.expander("Assessment settings"):
            threshold = st.slider(
                "Alert sensitivity", min_value=0.05, max_value=0.95,
                value=float(meta["threshold_example"]), step=0.05,
                help="A lower threshold flags more readings. The model score is not a calibrated probability.",
            )
        submitted = st.form_submit_button("Assess machine", type="primary", use_container_width=True)

with right:
    st.markdown('<div class="section-title">Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="helper">Your result will appear here.</div>', unsafe_allow_html=True)
    if submitted:
        if values["Process temperature [K]"] < values["Air temperature [K]"]:
            st.error("Process temperature should not be below air temperature. Check the readings and try again.")
        else:
            row = pd.DataFrame([{**values, "Type": typ}], columns=meta["features"])
            score = float(model.predict_proba(row)[0, 1])
            alert = score >= threshold
            color = "#ffad62" if alert else "#57d6bd"
            state = "Inspection recommended" if alert else "No alert at this setting"
            explanation = "The model score is above the selected alert threshold." if alert else "The model score is below the selected alert threshold."
            chip_bg = "rgba(255,173,98,.12)" if alert else "rgba(87,214,189,.12)"
            st.markdown(
                f'''<div class="result-card"><div class="result-eyebrow">Machine assessment</div><div class="result-title">{state}</div><div class="result-copy">{explanation}</div><div class="status-chip" style="color:{color};background:{chip_bg}">● &nbsp;{"Review readings" if alert else "Within selected limit"}</div><div class="score-ring" style="--score:{score*100:.2f};--ring-color:{color}"><div class="score-inner"><div class="score-number">{score:.0%}</div><div class="score-caption">Model score</div></div></div><div class="smallprint" style="text-align:center">Alert sensitivity: {threshold:.0%}</div></div>''',
                unsafe_allow_html=True,
            )
            st.caption("Model score is not a calibrated failure probability. Use it as a learning and inspection aid.")

            # Local sensitivity: replace one input at a time with a typical training value.
            impacts = []
            for feature in meta["features"]:
                typical_row = row.copy()
                typical_row.loc[:, feature] = reference_type if feature == "Type" else defaults[feature]
                typical_score = float(model.predict_proba(typical_row)[0, 1])
                impacts.append((feature, score - typical_score))
            impacts.sort(key=lambda item: abs(item[1]), reverse=True)
            feature_labels = {
                "Air temperature [K]": "Air temperature",
                "Process temperature [K]": "Process temperature",
                "Rotational speed [rpm]": "Rotational speed",
                "Torque [Nm]": "Torque",
                "Tool wear [min]": "Tool wear",
                "Type": "Product type",
            }
            st.markdown("**What influenced this score?**")
            for feature, change in impacts[:3]:
                direction = "raises" if change > 0 else "lowers" if change < 0 else "does not change"
                st.markdown(
                    f"- **{feature_labels.get(feature, feature)}** {direction} the score by **{abs(change):.1%}** compared with a typical value."
                )
            st.caption("One input is replaced at a time with its typical dataset value. This is a sensitivity check, not a causal explanation.")

            with st.expander("View assessment details"):
                st.dataframe(row.T.rename(columns={0: "Input"}), use_container_width=True)
                csv = row.assign(model_score=score, alert_threshold=threshold, alert=alert).to_csv(index=False).encode("utf-8")
                st.download_button("Download result", csv, "machine_assessment.csv", "text/csv")
    else:
        st.markdown('''<div class="result-card"><div class="result-eyebrow">Ready to assess</div><div class="placeholder-mark">⌁</div><div class="result-title" style="text-align:center">Enter readings to begin</div><div class="result-copy" style="text-align:center">The model will compare the operating conditions with patterns learned from the dataset.</div></div>''', unsafe_allow_html=True)
        st.caption("For the Machine Learning course · AI4I 2020 dataset")

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("About this project"):
    st.markdown("This course project applies a binary classification model to machine operating conditions. Identifier and failure-cause columns are excluded from the inputs to avoid target leakage.")
    st.markdown('<div class="smallprint">Educational prototype using a synthetic dataset. It is not validated for production, and its model score is not a calibrated risk.</div>', unsafe_allow_html=True)

st.markdown('<div class="smallprint" style="text-align:center;padding-top:1rem">MACHINA ML &nbsp;·&nbsp; Machine Learning Project</div>', unsafe_allow_html=True)

