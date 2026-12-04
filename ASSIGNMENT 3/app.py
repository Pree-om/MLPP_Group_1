import streamlit as st, numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")
st.title("Cat vs Dog Image Classifier")
model = tf.keras.models.load_model("model_EfficientNetB0.keras")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", width="stretch")
    x = np.array(img.resize((128, 128)))[None, ...].astype("float32")
    p = float(model.predict(x).ravel()[0])
    label = "Dog" if p >= 0.5 else "Cat"
    conf = p if p >= 0.5 else 1 - p
    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {conf*100:.2f}%")
