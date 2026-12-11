import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "breast_ultrasound_cnn.keras"
SETTINGS_PATH = ROOT / "model_settings.json"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000

st.set_page_config(page_title="SonoCare · Breast Ultrasound AI Study", page_icon="🩺", layout="centered")
st.title("SonoCare · Breast Ultrasound AI Study")
st.write("Upload a breast ultrasound image to view the model's educational classification output.")
st.warning(
    "Educational and research use only. This model is not a medical diagnosis tool. "
    "Do not use its output to guide patient care."
)


@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    from tensorflow import keras

    return keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_data

def load_settings():
    return json.loads(SETTINGS_PATH.read_text())


if not MODEL_PATH.is_file() or not SETTINGS_PATH.is_file():
    st.error(
        "The model files are missing. Keep breast_ultrasound_cnn.keras and "
        "model_settings.json in the same GitHub folder as app.py."
    )
    st.stop()

try:
    settings = load_settings()
except (OSError, json.JSONDecodeError) as exc:
    st.error(f"Could not read model_settings.json: {exc}")
    st.stop()

uploaded = st.file_uploader("Choose a JPG or PNG ultrasound image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    data = uploaded.getvalue()
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("Choose an image smaller than 8 MB.")
        st.stop()

    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPG and PNG images are supported.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image must be 16 megapixels or smaller.")
            image = ImageOps.exif_transpose(source).convert("L")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        st.error(f"Could not use that image: {exc}")
        st.stop()

    image_size = tuple(settings["image_size"])
    resized = image.resize(image_size, Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ..., None]
    batch /= settings["pixel_scale_divisor"]

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Uploaded ultrasound", use_container_width=True)
    with right:
        try:
            model = load_model()
            raw = model(batch, training=False).numpy()
            score = float(np.asarray(raw).reshape(-1)[0])
            threshold = float(settings["threshold"])
            label = settings["labels"][str(int(score >= threshold))]
            st.subheader("Model output")
            st.metric("Classification", label)
            st.metric("Model score", f"{score:.3f}")
            st.caption(f"Decision threshold: {threshold:.3f}")
        except Exception as exc:
            st.error(f"Could not load the model or create a prediction: {exc}")
