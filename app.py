
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="NightRoad Guardian",
    page_icon="🌙",
    layout="wide"
)

st.title("🌙 NightRoad Guardian")
st.write("AI-Powered Pothole Detection System")

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "yolo26_best.pt"
    return YOLO(str(path))

try:
    model = load_model()
    st.success("YOLO Model Loaded Successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

tab1, tab2 = st.tabs([
    "Image Upload",
    "Camera Detection"
])

with tab1:
    uploaded = st.file_uploader(
        "Upload road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Original Image")

        if st.button("Detect Potholes"):
            result = model.predict(
                image,
                conf=0.25,
                verbose=False
            )[0]

            st.image(
                result.plot(),
                channels="BGR",
                caption="Detection Result"
            )

            st.metric("Objects Detected", len(result.boxes))

with tab2:
    camera = st.camera_input("Capture road image")

    if camera:
        image = Image.open(camera).convert("RGB")

        if st.button("Detect Camera Image"):
            result = model.predict(
                image,
                conf=0.25,
                verbose=False
            )[0]

            st.image(
                result.plot(),
                channels="BGR",
                caption="Camera Detection Result"
            )

            st.metric("Objects Detected", len(result.boxes))
