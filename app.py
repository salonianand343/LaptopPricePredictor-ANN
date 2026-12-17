import os
import re
import pickle
import textwrap

import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


# =========================================================
# PAGE SETUP
# =========================================================
st.set_page_config(
    page_title="LaptopPrice AI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "laptop_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "columns.pkl")
DATA_PATH = os.path.join(BASE_DIR, "laptop_data.csv")


# =========================================================
# STYLING
# textwrap.dedent is important: it prevents HTML/CSS from
# being interpreted by Markdown as an indented code block.
# =========================================================
st.markdown(textwrap.dedent("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080b12;
    --panel: #111722;
    --panel2: #151e2c;
    --line: #263244;
    --muted: #9aa8ba;
    --white: #f4f7fb;
    --blue: #69a7ff;
    --cyan: #66e0d2;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(35, 83, 155, .18), transparent 32%),
        radial-gradient(circle at 90% 12%, rgba(26, 145, 151, .10), transparent 28%),
        var(--bg);
    color: var(--white);
}

header[data-testid="stHeader"] {
    background: rgba(8, 11, 18, .75);
}

.block-container {
    max-width: 1320px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 2px 24px 2px;
    border-bottom: 1px solid rgba(148, 163, 184, .13);
    margin-bottom: 26px;
}

.brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -.5px;
    color: #f8fafc;
}

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    margin-right: 9px;
    border-radius: 11px;
    background: linear-gradient(135deg, #3478ed, #20b9b0);
    color: white;
}

.top-pill {
    color: #9fb3ca;
    font-size: 12px;
    border: 1px solid #29384d;
    background: #111a28;
    border-radius: 30px;
    padding: 7px 12px;
}

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid #263b59;
    border-radius: 24px;
    padding: 36px 40px;
    background:
        radial-gradient(circle at 78% 50%, rgba(40, 117, 185, .23), transparent 28%),
        linear-gradient(115deg, #111d30 0%, #142b4b 55%, #102a35 100%);
    margin-bottom: 22px;
}

.eyebrow {
    color: #79d8d1;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.4px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    color: #f8fbff;
    font-size: clamp(32px, 4vw, 49px);
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -1.8px;
    margin: 0 0 14px 0;
}

.hero h1 span {
    color: #75b5ff;
}

.hero-copy {
    max-width: 560px;
    color: #b5c4d7;
    font-size: 14px;
    line-height: 1.8;
}

.hero-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 22px;
}

.hero-tag {
    border: 1px solid rgba(143, 183, 226, .24);
    color: #d1e4f7;
    background: rgba(9, 19, 34, .35);
    border-radius: 30px;
    padding: 7px 11px;
    font-size: 11px;
}

.device-wrap {
    min-height: 215px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.laptop {
    width: min(100%, 340px);
    transform: rotate(-4deg);
    filter: drop-shadow(0 24px 24px rgba(0,0,0,.38));
}

.laptop-screen {
    height: 174px;
    border: 7px solid #29394e;
    border-bottom-width: 10px;
    border-radius: 13px 13px 5px 5px;
    background: linear-gradient(145deg, #0d1828, #142c46);
    padding: 15px;
}

.screen-top {
    color: #8fa8c5;
    font-size: 9px;
    letter-spacing: 1px;
    margin-bottom: 15px;
}

.screen-price {
    color: #f5f9ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 28px;
    font-weight: 700;
}

.screen-sub {
    color: #82a1c1;
    font-size: 9px;
    margin-top: 2px;
}

.screen-bars {
    display: flex;
    gap: 6px;
    margin-top: 17px;
}

.screen-bars span {
    height: 6px;
    border-radius: 8px;
    background: linear-gradient(90deg, #3d83f6, #50c9bd);
}

.screen-bars span:nth-child(1) { width: 48%; }
.screen-bars span:nth-child(2) { width: 25%; opacity: .65; }
.screen-bars span:nth-child(3) { width: 15%; opacity: .4; }

.laptop-base {
    height: 12px;
    margin: 0 -15px;
    border-radius: 2px 2px 13px 13px;
    background: linear-gradient(180deg, #8b9caf, #344358 55%, #1c2838);
}

.section-head {
    margin: 30px 0 15px 0;
}

.section-kicker {
    color: #6ba9ff;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-head h2 {
    font-family: 'Space Grotesk', sans-serif;
    color: #f4f7fb;
    font-size: 24px;
    margin: 5px 0 3px 0;
}

.section-head p {
    color: #8f9db0;
    font-size: 13px;
    margin: 0;
}

div[data-testid="stForm"] {
    background: linear-gradient(145deg, rgba(19, 28, 42, .96), rgba(14, 21, 32, .96));
    border: 1px solid #27364b;
    border-radius: 19px;
    padding: 24px 25px 20px 25px;
}

.form-section {
    color: #eaf2fc;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
    padding: 5px 0 13px 0;
    margin: 4px 0 12px 0;
    border-bottom: 1px solid #263346;
}

.form-section span {
    color: #66b6ed;
    font-size: 11px;
    letter-spacing: 1px;
    margin-right: 9px;
}

label, .stSelectbox label {
    color: #c7d2e1 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div {
    background: #172235;
    border: 1px solid #34445d;
    border-radius: 10px;
    min-height: 43px;
}

div[data-baseweb="select"] span {
    color: #edf4ff !important;
}

.stSelectbox [data-testid="stWidgetLabel"] {
    margin-bottom: 5px;
}

.stButton > button, .stFormSubmitButton > button {
    width: 100%;
    min-height: 49px;
    border: 1px solid #4d8ef5;
    border-radius: 11px;
    background: linear-gradient(100deg, #2875e8, #4162dc);
    color: white;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: .2px;
    box-shadow: 0 8px 22px rgba(37, 99, 235, .18);
    transition: all .2s ease;
}

.stButton > button:hover, .stFormSubmitButton > button:hover {
    border-color: #75b5ff;
    background: linear-gradient(100deg, #3888fa, #586ff0);
    transform: translateY(-1px);
    color: white;
}

.result-panel {
    border: 1px solid #326b85;
    border-radius: 20px;
    padding: 25px;
    margin-top: 24px;
    background:
        radial-gradient(circle at 90% 10%, rgba(68, 207, 192, .13), transparent 30%),
        linear-gradient(130deg, #122b40, #12253b);
}

.result-label {
    color: #83d8d0;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-price {
    color: #ffffff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(32px, 5vw, 48px);
    font-weight: 700;
    margin: 7px 0;
}

.result-note {
    color: #a9bed1;
    font-size: 12px;
}

.summary-card {
    background: #111a28;
    border: 1px solid #26364b;
    border-radius: 14px;
    padding: 16px;
    min-height: 92px;
    margin-bottom: 10px;
}

.summary-label {
    color: #8ea2bb;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.summary-value {
    color: #eef5ff;
    font-size: 14px;
    font-weight: 700;
    margin-top: 7px;
    overflow-wrap: anywhere;
}

.footer {
    color: #68798e;
    text-align: center;
    font-size: 11px;
    padding: 28px 0 8px 0;
}

.stAlert {
    border-radius: 12px;
}

@media (max-width: 750px) {
    .hero { padding: 27px 22px; }
    .device-wrap { min-height: 170px; margin-top: 20px; }
    div[data-testid="stForm"] { padding: 17px 14px; }
}
</style>
"""), unsafe_allow_html=True)


# =========================================================
# LOAD MODEL + PREPROCESSING FILES
# =========================================================
@st.cache_resource
def load_assets():
    model = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)
    with open(COLUMNS_PATH, "rb") as file:
        feature_columns = pickle.load(file)
    return model, scaler, feature_columns


@st.cache_data
def load_dataset():
    data = pd.read_csv(DATA_PATH, encoding="latin-1")
    data.columns = data.columns.str.strip()
    return data


try:
    model, scaler, feature_columns = load_assets()
    df = load_dataset()
except Exception as error:
    st.error(f"Project files could not be loaded: {error}")
    st.info(
        "Keep app.py, laptop_model.keras, scaler.pkl, columns.pkl "
        "and laptop_data.csv in the same project folder."
    )
    st.stop()


# =========================================================
# DATASET-DRIVEN DROPDOWN OPTIONS
# =========================================================
def get_options(column):
    if column not in df.columns:
        raise KeyError(f"Column '{column}' was not found in laptop_data.csv")
    values = df[column].dropna().unique().tolist()
    return sorted(values, key=lambda value: str(value).lower())


def clean_numeric(value):
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    if not match:
        raise ValueError(f"Could not read a number from '{value}'")
    return float(match.group())


# =========================================================
# EXACT TRAINING PREPROCESSING
# Notebook: pd.get_dummies(..., drop_first=True)
# Numeric columns: Inches, Ram, Weight
# =========================================================
def predict_price(values):
    input_df = pd.DataFrame([values])

    categorical_columns = [
        "Company", "TypeName", "ScreenResolution",
        "Cpu", "Memory", "Gpu", "OpSys"
    ]

    encoded = pd.get_dummies(
        input_df,
        columns=categorical_columns,
        drop_first=True
    )

    # Match the feature order saved from X_train.
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    numeric_columns = ["Inches", "Ram", "Weight"]
    encoded[numeric_columns] = scaler.transform(encoded[numeric_columns])

    prediction = model.predict(
        encoded.to_numpy(dtype=np.float32),
        verbose=0
    )
    return float(np.asarray(prediction).reshape(-1)[0])


# =========================================================
# TOP NAVIGATION
# =========================================================
st.markdown(textwrap.dedent("""
<div class="topbar">
    <div class="brand"><span class="brand-mark">✦</span>LaptopPrice AI</div>
    <div class="top-pill">● &nbsp; ANN POWERED PRICE ESTIMATOR</div>
</div>
"""), unsafe_allow_html=True)


# =========================================================
# HERO
# =========================================================
hero_left, hero_right = st.columns([1.35, 1], gap="large")

with hero_left:
    st.markdown(textwrap.dedent("""
    <div class="hero">
        <div class="eyebrow">SMART LAPTOP PRICE PREDICTION</div>
        <h1>Know the value.<br><span>Choose smarter.</span></h1>
        <div class="hero-copy">
            Estimate a laptop's market price using its brand, display,
            processor, memory and hardware specifications. Get an
            instant AI-powered estimate in a clean, simple experience.
        </div>
        <div class="hero-tags">
            <div class="hero-tag">✦ Artificial Neural Network</div>
            <div class="hero-tag">⚡ Instant estimate</div>
            <div class="hero-tag">⌘ 10 laptop attributes</div>
        </div>
    </div>
    """), unsafe_allow_html=True)

with hero_right:
    st.markdown(textwrap.dedent("""
    <div class="hero device-wrap">
        <div class="laptop">
            <div class="laptop-screen">
                <div class="screen-top">LAPTOPPRICE AI &nbsp; / &nbsp; PRICE INSIGHT</div>
                <div class="screen-price">€ 1,249.00</div>
                <div class="screen-sub">Illustrative dashboard preview</div>
                <div class="screen-bars"><span></span><span></span><span></span></div>
            </div>
            <div class="laptop-base"></div>
        </div>
    </div>
    """), unsafe_allow_html=True)


# =========================================================
# FORM HEADING
# =========================================================
st.markdown(textwrap.dedent("""
<div class="section-head">
    <div class="section-kicker">CUSTOMIZE YOUR DEVICE</div>
    <h2>Build your laptop profile</h2>
    <p>Choose the specifications below and let the model estimate its price.</p>
</div>
"""), unsafe_allow_html=True)


# =========================================================
# LAPTOP INPUT FORM
# =========================================================
try:
    with st.form("laptop_profile_form"):
        st.markdown(
            '<div class="form-section"><span>01</span> Brand & display</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)
        with col1:
            brand = st.selectbox("Laptop brand", get_options("Company"))
            laptop_type = st.selectbox("Laptop type", get_options("TypeName"))
            screen_size = st.selectbox("Screen size (inches)", get_options("Inches"))
        with col2:
            resolution = st.selectbox(
                "Screen resolution", get_options("ScreenResolution")
            )
            ram = st.selectbox("RAM", get_options("Ram"))

        st.markdown(
            '<div class="form-section"><span>02</span> Performance & hardware</div>',
            unsafe_allow_html=True
        )

        col3, col4 = st.columns(2)
        with col3:
            processor = st.selectbox("Processor", get_options("Cpu"))
            storage = st.selectbox("Storage", get_options("Memory"))
        with col4:
            graphics = st.selectbox("Graphics card", get_options("Gpu"))
            weight = st.selectbox("Laptop weight", get_options("Weight"))

        st.markdown(
            '<div class="form-section"><span>03</span> Software</div>',
            unsafe_allow_html=True
        )
        operating_system = st.selectbox("Operating system", get_options("OpSys"))

        st.write("")
        submitted = st.form_submit_button("✦  PREDICT LAPTOP PRICE")

except Exception as error:
    st.error(f"Could not create the input form: {error}")
    st.stop()


# =========================================================
# PREDICTION RESULT
# =========================================================
if submitted:
    input_values = {
        "Company": brand,
        "TypeName": laptop_type,
        "Inches": clean_numeric(screen_size),
        "ScreenResolution": resolution,
        "Cpu": processor,
        "Ram": clean_numeric(ram),
        "Memory": storage,
        "Gpu": graphics,
        "OpSys": operating_system,
        "Weight": clean_numeric(weight)
    }

    try:
        with st.spinner("Analysing your laptop specifications..."):
            estimated_price = predict_price(input_values)

        if not np.isfinite(estimated_price) or estimated_price < 0:
            raise ValueError("The model returned an invalid price.")

        st.markdown(textwrap.dedent(f"""
        <div class="result-panel">
            <div class="result-label">YOUR ESTIMATED LAPTOP VALUE</div>
            <div class="result-price">€ {estimated_price:,.2f}</div>
            <div class="result-note">
                AI-generated estimate based on the specifications you selected.
                Actual selling prices may vary by seller, condition and market.
            </div>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(
            '<div class="section-head"><div class="section-kicker">DEVICE OVERVIEW</div>'
            '<h2>Your selected configuration</h2></div>',
            unsafe_allow_html=True
        )

        summary = [
            ("Brand", brand),
            ("Laptop type", laptop_type),
            ("Screen size", f"{screen_size} inches"),
            ("Resolution", resolution),
            ("Processor", processor),
            ("RAM", ram),
            ("Storage", storage),
            ("Graphics", graphics),
            ("Weight", weight),
            ("Operating system", operating_system)
        ]

        for start in range(0, len(summary), 5):
            cols = st.columns(5)
            for col, (label, value) in zip(cols, summary[start:start + 5]):
                with col:
                    st.markdown(textwrap.dedent(f"""
                    <div class="summary-card">
                        <div class="summary-label">{label}</div>
                        <div class="summary-value">{value}</div>
                    </div>
                    """), unsafe_allow_html=True)

        st.success("Price prediction completed.")

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.info(
            "Check that the model, scaler, saved feature columns and "
            "input preprocessing all come from the same training run."
        )


# =========================================================
# FOOTER
# =========================================================
st.markdown(textwrap.dedent("""
<div class="footer">
    LAPTOPPRICE AI &nbsp; · &nbsp; POWERED BY ARTIFICIAL NEURAL NETWORKS
    <br><br>
    Built with Python, TensorFlow and Streamlit
</div>
"""), unsafe_allow_html=True)
