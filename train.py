import numpy as np
import tensorflow as tf
from sklearn.utils import class_weight

from config import BATCH_SIZE, EPOCHS, LEARNING_RATE


def get_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=6, min_lr=1e-6, verbose=1
        ),
    ]


def train_model(model, train, val, epochs=EPOCHS):
    X_train, y_train = train
    weights = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_data=val,  # never the test set: early stopping would tune on it
        callbacks=get_callbacks(),
        class_weight=dict(enumerate(weights)),
        verbose=2,
    )
