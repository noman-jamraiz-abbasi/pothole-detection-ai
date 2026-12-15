from pathlib import Path
import streamlit as st
from PIL import Image
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"

st.set_page_config(
    page_title="Pothole AI | Road Assessment",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {background: #0b1220;}
    section[data-testid="stSidebar"] {background: #111c2e;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid #26364f;
           border-radius: 18px; background: linear-gradient(120deg,#14243a,#1b3048);}
    .hero h1 {color: #f8fafc; margin-bottom: .25rem;}
    .hero p {color: #b8c7d9; margin-bottom: 0;}
    div[data-testid="stMetric"] {background:#14243a; padding:16px;
        border:1px solid #26364f; border-radius:14px;}
    .note {color:#9fb0c5; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

with st.sidebar:
    st.markdown("## 🛣️ Pothole AI")
    st.caption("Deep-learning road surface inspection")
    confidence = st.slider("Detection confidence", 0.10, 0.95, 0.35, 0.05)
    st.divider()
    st.markdown("**Project information**")
    st.write("Model: YOLOv8n")
    st.write("Task: Object detection")
    st.write("School: MCE, NUST")

st.markdown("""
<div class="hero">
  <h1>Road Damage Intelligence Dashboard</h1>
  <p>Upload a road image to identify potholes, visualize bounding boxes and inspect model confidence.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python main.py` first and ensure models/best.pt exists.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

uploaded = st.file_uploader("Upload a road photograph", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    with st.spinner("Analysing road surface..."):
        result = model.predict(image, conf=confidence, imgsz=640, verbose=False)[0]
        annotated = result.plot()
        # Ultralytics returns BGR; convert for correct display.
        import cv2
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    confidences = boxes.conf.cpu().tolist() if count else []
    mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Potholes detected", count)
    c2.metric("Average confidence", f"{mean_conf*100:.1f}%" if count else "—")
    c3.metric("Highest confidence", f"{max(confidences)*100:.1f}%" if count else "—")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Original image")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("AI detection result")
        st.image(annotated, use_container_width=True)

    if count:
        rows = []
        for i, box in enumerate(boxes):
            xyxy = box.xyxy[0].cpu().tolist()
            rows.append({
                "Detection": i + 1,
                "Class": model.names[int(box.cls[0])],
                "Confidence": round(float(box.conf[0]) * 100, 2),
                "X-min": round(xyxy[0], 1),
                "Y-min": round(xyxy[1], 1),
                "X-max": round(xyxy[2], 1),
                "Y-max": round(xyxy[3], 1),
            })
        st.subheader("Detection details")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.success("No potholes detected above the selected confidence threshold.")

    from io import BytesIO
    output = Image.fromarray(annotated)
    buffer = BytesIO()
    output.save(buffer, format="PNG")
    st.download_button(
        "⬇️ Download annotated image",
        data=buffer.getvalue(),
        file_name="pothole_detection_result.png",
        mime="image/png",
    )
else:
    st.info("Upload an image to begin pothole detection.")
    st.markdown("""
    **Dashboard outputs**
    - Bounding boxes around detected potholes
    - Number of detections
    - Confidence score for each detection
    - Downloadable annotated image
    """)

st.markdown("---")
st.markdown(
    '<p class="note">Academic prototype only. Detection confidence is not a guarantee '
    'of real-world accuracy or a substitute for an engineering pavement inspection.</p>',
    unsafe_allow_html=True
)
