import tensorflow as tf
from sklearn.utils import class_weight
import numpy as np
from config import *

def get_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=40,  # increased patience
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.1,  # more aggressive LR reduction
            patience=15,
            min_lr=0.000001,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'best_cat_mood_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

def train_model(model, X_train, y_train, X_test, y_test):
    # Calculate class weights
    class_weights = class_weight.compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07
    )
    
    # Add learning rate scheduler
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=LEARNING_RATE,
        decay_steps=1000,
        decay_rate=0.9
    )
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=get_callbacks(),
        class_weight=class_weights_dict,
        verbose=1
    )
    
    return history
