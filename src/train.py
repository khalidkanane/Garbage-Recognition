# src/train.py
import os, argparse
import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from src.data_loader import get_generators
from src.model import build_baseline_cnn, build_transfer_model
from src.config import MODELS_DIR, EPOCHS, LEARNING_RATE

def main(model_type):
    train_gen, val_gen = get_generators()
    model = build_baseline_cnn() if model_type == "baseline" else build_transfer_model()
    model.compile(
        optimizer=optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    cb = [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, f"{model_type}.h5"),
            save_best_only=True
        ),
    ]
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=cb)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="baseline", choices=["baseline", "transfer"])
    args = p.parse_args()
    main(args.model)