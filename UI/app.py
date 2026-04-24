import streamlit as st
import pandas as pd
import time
from datetime import datetime

st.set_page_config(page_title="EdgeVision UI", layout="wide")

# SESSION STATE INIT

if "log" not in st.session_state:
    st.session_state.log = []

if "whitelist" not in st.session_state:
    st.session_state.whitelist = set()


# SIDEBAR

st.sidebar.title("⚙️ Controls")

# Backend selector
backend = st.sidebar.selectbox(
    "Select Backend",
    ["pytorch", "onnx_fp32", "onnx_int8"]
)

# Whitelist
st.sidebar.subheader("Authorized Plates")
plates_input = st.sidebar.text_area("Enter plates (one per line)")

if st.sidebar.button("Save"):
    st.session_state.whitelist = set(plates_input.split("\n"))

# Edge Emulator Table
st.sidebar.subheader("📊 Edge Emulator")

emulator_data = {
    "Device": ["Colab GPU", "Colab CPU", "Jetson Orin", "Jetson Nano", "Raspberry Pi"],
    "Total ms": [7, 76, 14, 55, 420],
    "FPS": [143, 13, 71, 18, 2]
}
st.sidebar.table(pd.DataFrame(emulator_data))

# MAIN PANEL

st.title("🚗 EdgeVision System")

# Upload
file = st.file_uploader("Upload Image or Video", type=["jpg", "png", "mp4"])


# OUTPUT

if file:
    start = time.time()

    st.image(file, caption="Uploaded Image", use_container_width=True)

    # Dummy detection (replace later)
    detected_class = "car"
    confidence = 0.91

    # Placeholder for eval3
    plate_text = None
    authorized = None

    # Status Banner
    st.info("🔍 Vehicle detection only — OCR pending")

    # Log
    entry = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Class": detected_class,
        "Conf": confidence,
        "Plate": "-",
        "Status": "detection only"
    }

    st.session_state.log.append(entry)


# LOG TABLE

st.subheader("📄 Detection Log")

if st.session_state.log:
    df = pd.DataFrame(st.session_state.log)
    st.dataframe(df)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", csv, "log.csv")