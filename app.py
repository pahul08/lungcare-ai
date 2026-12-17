import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "lungcare_model.keras"
LABELS_PATH = APP_DIR / "models" / "class_names.json"
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="LungCare AI | Educational Prototype",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f8fc; }
.block-container { padding-top: 2rem; max-width: 1180px; }
.hero { background: linear-gradient(120deg,#071b36,#123e68); padding: 2.2rem 2.4rem; border-radius: 22px; color: white; }
.hero h1 { font-family: Manrope,sans-serif; font-size: 2.35rem; margin: 0 0 .5rem 0; color: white; }
.hero p { color: #d7e8f7; font-size: 1.05rem; margin: 0; }
.pill { display:inline-block; padding:5px 11px; border-radius:99px; background:#dceeff; color:#14548a; font-size:.78rem; font-weight:700; margin-bottom:12px; }
.panel { background:white; border:1px solid #e2eaf2; border-radius:17px; padding:1.2rem 1.35rem; }
.small-muted { color:#60738a; font-size:.9rem; }
.warning { background:#fff7e6; border:1px solid #f4d28b; padding:13px 16px; border-radius:12px; color:#704b00; }
.metric { background:white; border:1px solid #e2eaf2; padding:15px; border-radius:14px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🫁 LungCare AI")
    st.caption("Computer vision • Educational prototype")
    page = st.radio("NAVIGATION", ["Home", "AI Scan Analysis", "About & Method"])
    st.divider()
    st.markdown("**Model status**")
    if MODEL_PATH.exists() and LABELS_PATH.exists():
        st.success("Trained model files found")
    else:
        st.warning("Model not installed yet")
    st.caption("This prototype is not a medical device.")

def load_model():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return None, None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        labels = json.loads(LABELS_PATH.read_text())
        return model, labels
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        return None, None

@st.cache_resource
def cached_model():
    return load_model()

model, class_names = cached_model()

def prepare_image(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

if page == "Home":
    st.markdown("""
    <div class="hero">
      <div class="pill">AI-POWERED MEDICAL IMAGING • SCHOOL PROJECT</div>
      <h1>Understand lung images with AI.</h1>
      <p>An educational computer-vision prototype that demonstrates how a trained image-classification model can analyse chest X-ray images.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="panel"><h3>01 · Upload</h3><p class="small-muted">Choose a chest X-ray image in JPG, JPEG or PNG format.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><h3>02 · Analyse</h3><p class="small-muted">The trained CNN processes the image and calculates class probabilities.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel"><h3>03 · Review</h3><p class="small-muted">View the model output and its limitations in a clear dashboard.</p></div>', unsafe_allow_html=True)
    st.write("")
    if model is None:
        st.info("The website interface is ready. To enable real predictions, train the model and add `models/lungcare_model.keras` and `models/class_names.json`. Follow the README included with this project.")
    else:
        st.success("The trained model is connected. Open **AI Scan Analysis** to test it.")
    st.markdown("""
    <div class="warning"><b>Important safety notice:</b> This is a student demonstration only. It is not clinically validated and cannot diagnose, screen for, or rule out lung cancer. Never use its output to make healthcare decisions. A qualified radiologist or doctor must interpret medical images.</div>
    """, unsafe_allow_html=True)

elif page == "AI Scan Analysis":
    st.title("AI Scan Analysis")
    st.markdown('<p class="small-muted">Upload a chest X-ray image for an educational model demonstration.</p>', unsafe_allow_html=True)
    if model is None:
        st.error("No trained model is installed yet. The app will not invent a result.")
        st.markdown("""
        **To activate analysis:**
        1. Prepare labelled images in `dataset/normal/` and `dataset/cancer/`.
        2. Run `python train.py`.
        3. Commit the generated files in `models/` to your GitHub repository.
        4. Redeploy or reboot the Streamlit app.
        """)
    uploaded = st.file_uploader("Upload chest X-ray", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            st.markdown("### Analysis")
            if model is not None and st.button("Analyse image", type="primary", use_container_width=True):
                with st.spinner("Processing image..."):
                    batch = prepare_image(image)
                    probs = model.predict(batch, verbose=0)[0]
                    best_idx = int(np.argmax(probs))
                    predicted = class_names[best_idx]
                    confidence = float(probs[best_idx]) * 100
                st.metric("Model output", predicted.replace("_", " ").title())
                st.metric("Model confidence", f"{confidence:.1f}%")
                st.caption("Confidence is the model's score for its predicted class, not the probability that a person has or does not have cancer.")
                st.markdown("**Class scores**")
                for label, score in zip(class_names, probs):
                    st.write(f"{label.replace('_',' ').title()} · {score*100:.1f}%")
                    st.progress(float(score))
                st.markdown('<div class="warning">Educational output only. This result is not a diagnosis and must not guide medical decisions.</div>', unsafe_allow_html=True)
            elif model is None:
                st.caption("Prediction becomes available after a trained model is installed.")

elif page == "About & Method":
    st.title("About the project")
    st.markdown("""
    ### Problem
    Reading medical images requires specialist expertise. This project demonstrates a supervised-learning workflow for image classification.

    ### AI approach
    - **Model:** MobileNetV2 transfer learning with a small classification head.
    - **Input:** Labelled chest X-ray images.
    - **Task:** Two-class educational image classification (the folder names define the classes).
    - **Evaluation:** Held-out validation accuracy and loss are reported during training.

    ### Workflow
    1. Collect appropriately licensed, labelled images.
    2. Split images into training and validation sets.
    3. Resize and preprocess images.
    4. Train the model using transfer learning.
    5. Evaluate on held-out data.
    6. Deploy the model behind this website.

    ### Limitations
    Dataset bias, image quality, patient overlap, class imbalance and differences between hospitals can seriously affect performance. A high validation score does not establish clinical safety. This project is not a medical device.
    """)
    st.markdown("**SDG alignment:** SDG 3 – Good Health and Well-being.")
