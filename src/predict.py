
# src/predict.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from src.config import IMG_SIZE, CLASS_NAMES, MODELS_DIR
import os

def predict(img_path, model_name="transfer"):
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{model_name}.h5"))
    img = image.load_img(img_path, target_size=IMG_SIZE)
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)[0]
    idx = preds.argmax()
    return CLASS_NAMES[idx], float(preds[idx])

if __name__ == "__main__":
    print(predict("path/to/test_image.jpg"))