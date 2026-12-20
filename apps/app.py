# app/app.py
import streamlit as st
from PIL import Image
import numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing import image
import os
import urllib.request

IMG_SIZE = (224, 224)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MODEL_PATH = "../models/transfer.h5"
MODEL_URL = "https://github.com/khalidkanane/Garbage-Recognition/blob/main/models/transfer.h5"


st.title("🗑️ Garbage Classifier")




@st.cache_resource
def load_model():
    if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1024 * 1024:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded", use_column_width=True)
    arr = np.expand_dims(np.array(img.resize(IMG_SIZE)) / 255.0, axis=0)
    preds = model.predict(arr)[0]
    st.write(f"**Prediction:** {CLASS_NAMES[preds.argmax()]}")
    st.write(f"**Confidence:** {preds.max():.2%}")