
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
import torch
import cv2
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AEROSCAN | Wind Turbine Inspection",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATHS = {
    "Baseline YOLO11s": MODEL_DIR / "baseline.pt",
    "Optimised YOLO11s": MODEL_DIR / "optimised.pt"
}

CLASS_NAMES = [
    "Oil leakage",
    "Paint cracks",
    "Localized damage",
    "Lightning strikes",
    "Surface stains",
    "Erosion",
    "Coating detachment",
    "Protective film damage",
    "Pinholes"
]


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):
    return YOLO(str(model_path))


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("AEROSCAN")
st.subheader("UAV-Based Wind Turbine Blade Inspection")

st.markdown(
    "An experimental deep-learning system for detecting "
    "and localising surface defects on wind turbine blades."
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Inspection Settings")

selected_model = st.sidebar.selectbox(
    "Select Detection Model",
    list(MODEL_PATHS.keys())
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

model_path = MODEL_PATHS[selected_model]

if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.info("Check that both checkpoint files are inside the models folder.")
    st.stop()

model = load_model(model_path)

device = 0 if torch.cuda.is_available() else "cpu"

st.sidebar.caption(
    f"Processing device: {'NVIDIA GPU' if device == 0 else 'CPU'}"
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.header("Blade Image Inspection")

uploaded_file = st.file_uploader(
    "Upload a wind turbine blade image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("Run Defect Detection", type="primary"):

        with st.spinner("Analysing blade image..."):

            image_array = cv2.cvtColor(
                __import__("numpy").array(image),
                cv2.COLOR_RGB2BGR
            )

            image_size = (
                800 if selected_model == "Optimised YOLO11s"
                else 640
            )

            results = model.predict(
                source=image_array,
                conf=confidence,
                imgsz=image_size,
                device=device,
                verbose=False
            )

            result = results[0]

            annotated_image = cv2.cvtColor(
                result.plot(),
                cv2.COLOR_BGR2RGB
            )

        with col2:
            st.subheader("Detection Output")
            st.image(
                annotated_image,
                use_container_width=True
            )

        st.divider()
        st.header("Inspection Results")

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:

            st.warning(
                "No defects detected at the selected confidence threshold."
            )

        else:

            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()

            detection_data = []

            for class_id, score in zip(class_ids, confidences):
                detection_data.append({
                    "Defect": CLASS_NAMES[class_id],
                    "Confidence": round(float(score) * 100, 2)
                })

            df = pd.DataFrame(detection_data)

            total_detections = len(df)
            unique_classes = df["Defect"].nunique()

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Total Detections",
                total_detections
            )

            metric2.metric(
                "Defect Categories Identified",
                unique_classes
            )

            st.subheader("Detected Defects")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Defect Distribution")

            counts = (
                df["Defect"]
                .value_counts()
                .rename_axis("Defect")
                .reset_index(name="Count")
            )

            st.bar_chart(
                counts,
                x="Defect",
                y="Count"
            )

            output = BytesIO()
            Image.fromarray(annotated_image).save(
                output,
                format="PNG"
            )

            st.download_button(
                label="Download Annotated Image",
                data=output.getvalue(),
                file_name="aeroscan_detection.png",
                mime="image/png"
            )

st.divider()

st.caption(
    "AEROSCAN is an experimental visual defect detection system. "
    "Its predictions are not a structural integrity assessment or "
    "a certification of wind turbine blade safety. Human inspection "
    "and expert verification remain necessary."
)
