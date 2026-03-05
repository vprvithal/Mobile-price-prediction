import streamlit as st
import numpy as np
import joblib
import time

# =========================
# LOAD MODEL + ENCODERS
# =========================
model = joblib.load("mobile_price_model.pkl")
brand_encoder = joblib.load("brand_encoder.pkl")
proc_encoder = joblib.load("processor_encoder.pkl")

st.set_page_config(page_title="Mobile Price AI", page_icon="📱", layout="centered", initial_sidebar_state="collapsed")

# =========================
# STYLE
# =========================
st.markdown("""
<style>

/* hide sidebar */
[data-testid="stSidebar"] {display:none}

/* animated background */
.stApp {
    background: linear-gradient(270deg,#0f2027,#203a43,#2c5364,#000);
    background-size:800% 800%;
    animation: gradientMove 18s ease infinite;
}
@keyframes gradientMove {
    0%{background-position:0% 50%}
    50%{background-position:100% 50%}
    100%{background-position:0% 50%}
}

/* glass card */
.glass {
    background: rgba(255,255,255,0.07);
    border-radius: 22px;
    padding: 32px;
    backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.6);
}

/* title */
.title {
    font-size:50px;
    text-align:center;
    font-weight:900;
    color:white;
    text-shadow:0 0 20px #00e5ff;
}
.sub {text-align:center;color:#b0bec5;margin-bottom:30px}

/* number input style */
input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid #00e5ff44 !important;
    border-radius: 10px !important;
    color: white !important;
}
input:focus {
    border: 1px solid #00e5ff !important;
    box-shadow: 0 0 10px #00e5ff;
}

/* button */
.stButton>button {
    background: linear-gradient(90deg,#00e5ff,#2979ff);
    color:white;
    border:none;
    padding:12px 32px;
    border-radius:12px;
    font-size:18px;
    transition:0.3s;
}
.stButton>button:hover {
    transform:scale(1.1);
    box-shadow:0 0 25px #00e5ff;
}

/* result */
.result-card {
    background: rgba(0,255,156,0.08);
    border-radius: 18px;
    padding: 25px;
    text-align:center;
    animation: pop 0.6s ease;
}
.price {
    font-size:54px;
    font-weight:900;
    color:#00ff9c;
}
.badge {
    display:inline-block;
    padding:6px 14px;
    border-radius:20px;
    background:#00e5ff33;
    color:#00e5ff;
    margin-top:10px;
}
@keyframes pop {
    0%{transform:scale(0.6);opacity:0}
    100%{transform:scale(1);opacity:1}
}

</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.markdown('<div class="title">📱 Mobile Price AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Enter smartphone specs</div>', unsafe_allow_html=True)

# =========================
# INPUT CARD
# =========================
st.markdown('<div class="glass">', unsafe_allow_html=True)

brand_list = list(brand_encoder.classes_)
processor_list = list(proc_encoder.classes_)

brand = st.selectbox("Brand", brand_list)
processor = st.selectbox("Processor", processor_list)

col1, col2 = st.columns(2)

with col1:
    ram = st.number_input("RAM (GB)", min_value=1, max_value=64, value=8)
    front = st.number_input("Front Camera (MP)", min_value=1.0, max_value=64.0, value=16.0)
    battery = st.number_input("Battery (mAh)", min_value=2000, max_value=10000, value=4500)

with col2:
    back = st.number_input("Back Camera (MP)", min_value=8.0, max_value=200.0, value=64.0)
    screen = st.number_input("Screen Size (inches)", min_value=4.5, max_value=7.5, value=6.5)
    year = st.number_input("Launch Year", min_value=2018, max_value=2026, value=2024)

st.markdown('</div>', unsafe_allow_html=True)

# =========================
# PREDICTION
# =========================
st.write("")
predict = st.button("🚀 Predict Price")

if predict:
    with st.spinner("AI analyzing smartphone DNA..."):
        time.sleep(1.0)

    brand_enc = brand_encoder.transform([brand])[0]
    proc_enc = proc_encoder.transform([processor])[0]

    features = np.array([[brand_enc, ram, front, back, battery, screen, year, proc_enc]])
    price = model.predict(features)[0] * 1000 - 3000

    if price < 20000:
        tier = "Budget"
    elif price < 40000:
        tier = "Mid-Range"
    elif price < 70000:
        tier = "Premium"
    else:
        tier = "Flagship"

    st.markdown(f"""
    <div class="result-card">
        <div class="price">₹ {int(price):,}</div>
        <div class="badge">{tier} • {processor}</div>
    </div>
    """, unsafe_allow_html=True)
