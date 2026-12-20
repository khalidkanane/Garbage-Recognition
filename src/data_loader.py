# src/data_loader.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import DATA_DIR, IMG_SIZE, BATCH_SIZE, VAL_SPLIT, TEST_SPLIT, SEED

def get_generators():
    # Train augmentation
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=VAL_SPLIT + TEST_SPLIT
    )
    # Val/Test: no augmentation
    val_test = ImageDataGenerator(rescale=1./255, validation_split=VAL_SPLIT + TEST_SPLIT)

    train_gen = train_aug.flow_from_directory(
        DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="training", seed=SEED
    )
    temp_gen = val_test.flow_from_directory(
        DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="validation", seed=SEED
    )
    return train_gen, temp_gen