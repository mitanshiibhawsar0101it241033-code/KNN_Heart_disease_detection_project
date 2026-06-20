import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import warnings
import os

warnings.filterwarnings("ignore")

# Resolve knn.pkl relative to this script's own folder, so the app finds it
# no matter what directory it's launched from.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "knn.pkl")

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="PulseIQ • KNN Heart Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Approximate population statistics for the classic 13-feature heart-disease
# dataset this model was trained on. The model itself only stores the
# already-standardized training data (no scaler was bundled with the .pkl),
# so we standardize new inputs with these reference statistics before
# handing them to the KNN model.
FEATURE_STATS = {
    "age":      {"mean": 54.4, "std": 9.0},
    "sex":      {"mean": 0.68, "std": 0.47},
    "cp":       {"mean": 0.97, "std": 1.03},
    "trestbps": {"mean": 131.6, "std": 17.5},
    "chol":     {"mean": 246.5, "std": 51.8},
    "fbs":      {"mean": 0.15, "std": 0.36},
    "restecg":  {"mean": 0.53, "std": 0.53},
    "thalach":  {"mean": 149.6, "std": 22.9},
    "exang":    {"mean": 0.33, "std": 0.47},
    "oldpeak":  {"mean": 1.04, "std": 1.16},
    "slope":    {"mean": 1.40, "std": 0.62},
    "ca":       {"mean": 0.73, "std": 1.02},
    "thal":     {"mean": 2.31, "std": 0.61},
}
FEATURE_ORDER = list(FEATURE_STATS.keys())

def standardize(raw_values: dict) -> np.ndarray:
    row = []
    for f in FEATURE_ORDER:
        v = raw_values[f]
        m, s = FEATURE_STATS[f]["mean"], FEATURE_STATS[f]["std"]
        row.append((v - m) / s)
    return np.array(row).reshape(1, -1)

# ----------------------------------------------------------------------------
# STYLE — glassmorphism / neon-pulse theme
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Sora:wght@300;400;600;800&display=swap');

html, body, [class*="css"]  { font-family: 'Sora', sans-serif; }

.stApp {
    background: radial-gradient(circle at 15% 20%, #1b2740 0%, #0c1224 45%, #060911 100%);
    color: #eef1f8;
}

#MainMenu, header, footer {visibility: hidden;}

/* ---- Hero banner ---- */
.hero {
    padding: 2.2rem 2.4rem;
    border-radius: 24px;
    background: linear-gradient(120deg, rgba(255,60,90,0.18), rgba(0,212,255,0.10));
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute; inset: 0;
    background: radial-gradient(circle at 90% 10%, rgba(255,60,90,0.25), transparent 60%);
    pointer-events: none;
}
.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #ff5c7a, #00d4ff 70%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.hero p {
    color: #aab4cc;
    font-size: 1.02rem;
    margin-top: 0.4rem;
    max-width: 700px;
}
.pulse-dot {
    display:inline-block; width:12px; height:12px; border-radius:50%;
    background:#ff4d6d; margin-right:8px;
    box-shadow: 0 0 0 0 rgba(255,77,109, 0.7);
    animation: pulse 1.6s infinite;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(255,77,109, 0.55); }
    70%  { box-shadow: 0 0 0 14px rgba(255,77,109, 0); }
    100% { box-shadow: 0 0 0 0 rgba(255,77,109, 0); }
}

/* ---- Glass cards ---- */
.glass {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    backdrop-filter: blur(6px);
    box-shadow: 0 6px 24px rgba(0,0,0,0.25);
    margin-bottom: 1.2rem;
}
.glass h3 { margin-top:0; font-family:'Space Grotesk', sans-serif; }

.section-tag {
    display:inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #00d4ff;
    background: rgba(0,212,255,0.10);
    border: 1px solid rgba(0,212,255,0.25);
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1426 0%, #090d18 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stSlider, section[data-testid="stSidebar"] .stSelectbox {
    margin-bottom: 0.3rem;
}

/* ---- Predict button ---- */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #ff4d6d, #ff8a3d);
    color: white;
    font-weight: 700;
    font-size: 1.05rem;
    border: none;
    padding: 0.85rem 0;
    border-radius: 14px;
    box-shadow: 0 6px 18px rgba(255,77,109,0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(255,77,109,0.5);
    color: white;
}

/* ---- Result banners ---- */
.result-high {
    border-radius: 20px;
    padding: 1.6rem 1.8rem;
    background: linear-gradient(120deg, rgba(255,45,85,0.22), rgba(255,45,85,0.05));
    border: 1px solid rgba(255,45,85,0.4);
}
.result-low {
    border-radius: 20px;
    padding: 1.6rem 1.8rem;
    background: linear-gradient(120deg, rgba(0,230,160,0.20), rgba(0,230,160,0.04));
    border: 1px solid rgba(0,230,160,0.4);
}
.result-title { font-family:'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight:700; margin-bottom:4px;}
.result-sub { color:#c4cbe0; font-size:0.95rem; }

.neighbor-chip {
    display:inline-block;
    padding: 5px 12px;
    margin: 3px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.chip-risk { background: rgba(255,45,85,0.18); border:1px solid rgba(255,45,85,0.4); color:#ff8da3; }
.chip-safe { background: rgba(0,230,160,0.18); border:1px solid rgba(0,230,160,0.4); color:#5be8b9; }

footer-note { color:#6c7693; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🫀 PulseIQ</h1>
    <p><span class="pulse-dot"></span><b>K-Nearest-Neighbors</b> heart disease risk engine — trained on 242 patient
    records across 13 clinical markers. Adjust the panel on the left and let the model find your closest
    matches in its memory.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# SIDEBAR — INPUTS
# ----------------------------------------------------------------------------
st.sidebar.markdown("## 🧬 Patient Profile")
st.sidebar.caption("Fill in the clinical readings below.")

st.sidebar.markdown("**Demographics**")
age = st.sidebar.slider("Age", 20, 90, 54)
sex_label = st.sidebar.selectbox("Sex", ["Male", "Female"])
sex = 1 if sex_label == "Male" else 0

st.sidebar.markdown("**Chest Pain & ECG**")
cp = st.sidebar.selectbox(
    "Chest pain type", [0, 1, 2, 3],
    format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x]
)
restecg = st.sidebar.selectbox(
    "Resting ECG result", [0, 1, 2],
    format_func=lambda x: ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"][x]
)
slope = st.sidebar.selectbox(
    "ST segment slope (peak exercise)", [0, 1, 2],
    format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x]
)

st.sidebar.markdown("**Vitals**")
trestbps = st.sidebar.slider("Resting blood pressure (mm Hg)", 80, 220, 130)
chol = st.sidebar.slider("Serum cholesterol (mg/dl)", 100, 600, 240)
thalach = st.sidebar.slider("Max heart rate achieved", 60, 220, 150)
fbs_label = st.sidebar.selectbox("Fasting blood sugar > 120 mg/dl?", ["No", "Yes"])
fbs = 1 if fbs_label == "Yes" else 0

st.sidebar.markdown("**Exercise & Vessels**")
exang_label = st.sidebar.selectbox("Exercise-induced angina?", ["No", "Yes"])
exang = 1 if exang_label == "Yes" else 0
oldpeak = st.sidebar.slider("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
ca = st.sidebar.selectbox("Major vessels colored by fluoroscopy", [0, 1, 2, 3, 4])
thal = st.sidebar.selectbox(
    "Thalassemia", [0, 1, 2, 3],
    format_func=lambda x: ["Unknown", "Normal", "Fixed defect", "Reversible defect"][x]
)

predict_clicked = st.sidebar.button("🔍  Run Prediction")

raw_input = {
    "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
    "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
    "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
}

# ----------------------------------------------------------------------------
# MAIN AREA
# ----------------------------------------------------------------------------
col_main, col_side = st.columns([1.5, 1])

with col_main:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<span class="section-tag">Live Result</span>', unsafe_allow_html=True)

    if predict_clicked:
        X = standardize(raw_input)
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        risk_proba = proba[1] if len(proba) > 1 else proba[0]

        if pred == 1:
            st.markdown(f"""
            <div class="result-high">
                <div class="result-title">⚠️ Elevated Risk Detected</div>
                <div class="result-sub">The model places this profile in the <b>higher-risk</b> cluster,
                with an estimated risk score of <b>{risk_proba*100:.1f}%</b>.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-low">
                <div class="result-title">✅ Low Risk Profile</div>
                <div class="result-sub">The model places this profile in the <b>lower-risk</b> cluster,
                with an estimated risk score of <b>{risk_proba*100:.1f}%</b>.</div>
            </div>
            """, unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_proba * 100,
            number={"suffix": "%", "font": {"size": 38, "color": "#eef1f8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#5a6585"},
                "bar": {"color": "#ff4d6d" if pred == 1 else "#00e6a0"},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(0,230,160,0.18)"},
                    {"range": [40, 70], "color": "rgba(255,180,60,0.18)"},
                    {"range": [70, 100], "color": "rgba(255,45,85,0.20)"},
                ],
            },
            title={"text": "Predicted Risk Score", "font": {"size": 14, "color": "#aab4cc"}},
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(t=40, b=10, l=20, r=20),
            font={"color": "#eef1f8"},
        )
        st.plotly_chart(fig, use_container_width=True)

        # ---- KNN explainability: nearest neighbors ----
        st.markdown('<span class="section-tag">Why this result · Nearest Matches</span>', unsafe_allow_html=True)
        k = model.n_neighbors
        dists, idxs = model.kneighbors(X, n_neighbors=k)
        st.write(f"PulseIQ compared this profile against its memory of {model._fit_X.shape[0]} patients "
                 f"and found its **{k} closest matches**:")
        chips = ""
        for d, i in zip(dists[0], idxs[0]):
            label = model._y[i]
            cls = "chip-risk" if label == 1 else "chip-safe"
            text = "High risk" if label == 1 else "Low risk"
            chips += f'<span class="neighbor-chip {cls}">{text} · distance {d:.2f}</span>'
        st.markdown(chips, unsafe_allow_html=True)

    else:
        st.info("Set the patient's clinical values in the sidebar, then click **Run Prediction** "
                "to see PulseIQ's risk assessment.")
    st.markdown('</div>', unsafe_allow_html=True)

with col_side:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<span class="section-tag">Model Snapshot</span>', unsafe_allow_html=True)
    st.markdown(f"""
    - **Algorithm:** K-Nearest Neighbors
    - **k (neighbors):** {model.n_neighbors}
    - **Distance metric:** {model.metric}
    - **Training samples:** {model._fit_X.shape[0]}
    - **Features used:** {model.n_features_in_}
    - **Classes:** Low risk (0) / High risk (1)
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<span class="section-tag">Current Inputs</span>', unsafe_allow_html=True)
    st.json(raw_input)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<p style="text-align:center; color:#5a6585; font-size:0.8rem; margin-top:1.2rem;">
PulseIQ is an educational demo built on a KNN classifier — not a medical device. Always consult a
qualified physician for real diagnosis. Inputs are standardized using reference population statistics
since the original scaler was not bundled with the model file.
</p>
""", unsafe_allow_html=True)