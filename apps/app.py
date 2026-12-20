import os
import urllib.request
from pathlib import Path
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

APP_ROOT = Path(__file__).resolve().parent
MODEL_PATH = str(APP_ROOT.parent / "models" / "transfer.h5")
MODEL_URL = "https://github.com/khalidkanane/Garbage-Recognition/tree/main/models/transfer.h5?raw=true"

@st.cache_resource
def load_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1024 * 1024:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()