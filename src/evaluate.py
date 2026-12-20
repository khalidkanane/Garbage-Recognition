# src/evaluate.py
import numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from src.data_loader import get_generators
from src.config import MODELS_DIR, OUTPUTS_DIR, CLASS_NAMES
import os

def main():
    _, val_gen = get_generators()
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "transfer.h5"))
    y_pred = np.argmax(model.predict(val_gen), axis=1)
    y_true = val_gen.classes

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.savefig(os.path.join(OUTPUTS_DIR, "figures", "confusion_matrix.png"))

if __name__ == "__main__":
    main()