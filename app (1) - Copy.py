"""Website for: Crack Detection from Images Using Deep Learning"""
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Crack Detection", page_icon="🔍", layout="centered")

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "crack_detection_model.keras"
RESULTS = BASE / "results"
IMG_SIZE = 120  # must be the same size used in training

LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<rect width="100" height="100" rx="20" fill="#1f4e79"/>
<polyline points="52,10 43,32 57,47 41,66 49,90" fill="none" stroke="#ffffff" stroke-width="4"/>
<circle cx="52" cy="48" r="27" fill="none" stroke="#ffb703" stroke-width="7"/>
<line x1="72" y1="68" x2="90" y2="88" stroke="#ffb703" stroke-width="9" stroke-linecap="round"/>
</svg>"""

st.markdown("""<style>
.banner {background: linear-gradient(135deg, #1f4e79, #2a9d8f); color: white;
         padding: 1.4rem; border-radius: 16px; text-align: center; margin-bottom: 1rem;}
.banner h1 {color: white; font-size: clamp(1.4rem, 5vw, 2.2rem); margin: 0; padding: 0;}
.banner p {margin: .5rem 0 0 0;}
div.stButton > button {width: 100%; font-weight: 600;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained CNN only once."""
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH)


def predict(picture):
    """Return (is_crack, confidence between 0 and 1)."""
    pixels = cv2.resize(np.array(picture), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    batch = pixels[np.newaxis].astype("float32")
    crack_probability = float(load_model().predict(batch, verbose=0)[0][0])
    is_crack = crack_probability >= 0.5
    return is_crack, crack_probability if is_crack else 1 - crack_probability


def read_json(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


left, middle, right = st.columns([2, 1, 2])
middle.image(LOGO, width=90)
st.markdown('<div class="banner"><h1>Crack Detection from Images Using Deep Learning</h1>'
            '<p>Upload a concrete photo and let a CNN check it for cracks</p></div>',
            unsafe_allow_html=True)

home, performance, about, method, features = st.tabs(
    ["🏠 Home", "📈 Performance", "ℹ️ About", "🧪 Methodology", "⭐ Features"])

with home:
    if not MODEL_PATH.exists():
        st.error("Model file not found. Upload crack_detection_model.keras "
                 "into the 'model' folder on GitHub.")
    else:
        uploaded = st.file_uploader("Upload Image (close-up photo of concrete)",
                                    type=["jpg", "jpeg", "png"])
        if uploaded is None:
            st.info("Choose a JPG or PNG image to begin.")
        else:
            try:
                picture = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            except Exception:
                st.error("This file could not be opened as an image.")
            else:
                st.image(picture, caption="Uploaded image", width="stretch")
                if st.button("🔍 Predict", type="primary"):
                    with st.spinner("Checking the image..."):
                        is_crack, confidence = predict(picture)
                    if is_crack:
                        st.error("## ⚠️ Crack Detected")
                    else:
                        st.success("## ✅ No Crack Detected")
                    st.metric("Prediction confidence", f"{confidence:.2%}")
                    st.progress(confidence)
    st.caption("This is a student project. It is not a replacement for inspection "
               "by a qualified civil engineer.")

with performance:
    history, metrics = read_json("history.json"), read_json("metrics.json")
    if not history or not metrics:
        st.warning("Training results not found. Upload the 'results' folder to GitHub.")
    else:
        one, two = st.columns(2)
        one.metric("Test accuracy", f"{metrics['test_accuracy']:.2%}")
        two.metric("Test loss", f"{metrics['test_loss']:.4f}")
        st.caption(f"Measured on {metrics['test_images']} images the model did not train on.")
        for title, key in [("Accuracy", "accuracy"), ("Loss", "loss")]:
            st.subheader(f"{title} graph")
            st.line_chart({"Training": history[key], "Validation": history["val_" + key]},
                          x_label="Epoch (first = 0)", y_label=title)
        if (RESULTS / "confusion_matrix.png").exists():
            st.subheader("Confusion matrix")
            st.image(str(RESULTS / "confusion_matrix.png"))

with about:
    st.header("About Project")
    st.write("Cracks can be an early sign of damage in buildings, bridges and roads. "
             "Checking every surface by eye takes time. This project uses a "
             "Convolutional Neural Network (CNN) to sort concrete images into two "
             "classes: **Crack Detected** and **No Crack Detected**.")
    st.subheader("Dataset")
    st.write("Concrete Crack Images for Classification by Çağlar Fırat Özgenel "
             "(Mendeley Data). The photos come from METU campus buildings.")
    st.link_button("View dataset", "https://data.mendeley.com/datasets/5y9wdsg2zt/2")
    st.subheader("Limitations")
    st.markdown("- Works best on close-up concrete photos\n"
                "- Very thin cracks in large photos can be missed after resizing\n"
                "- Shadows, joints or wires may be mistaken for cracks\n"
                "- It always picks one of two classes, even for a photo that is not concrete")

with method:
    st.header("Methodology")
    st.markdown("""
1. **Data collection:** labeled crack and no-crack images
2. **Preprocessing:** read with OpenCV, convert to RGB, resize to 120×120
3. **Splitting:** 70% training, 15% validation, 15% testing
4. **Augmentation:** random flips and contrast changes during training
5. **CNN model:** pixel scaling, 4 convolution blocks, then dense layers
6. **Training:** Adam optimizer, binary cross-entropy loss, early stopping
7. **Evaluation:** test accuracy, loss and confusion matrix
8. **Deployment:** GitHub and Streamlit Community Cloud
""")

with features:
    st.header("Project Features")
    st.markdown("""
- 📤 Image upload and preview
- 🤖 Prediction by a trained CNN
- 📊 Confidence for each prediction
- 📈 Accuracy and loss graphs from real training
- 📱 Works on computers and mobile phones
""")
