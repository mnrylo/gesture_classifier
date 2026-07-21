# model.py
import tensorflow as tf
from keras.models import Sequential
from keras.layers import (Input, Conv1D, BatchNormalization, LayerNormalization,
                                     MaxPooling1D, Dropout, Bidirectional, LSTM,
                                     MultiHeadAttention, GlobalAveragePooling1D, Dense)
from keras import regularizers, initializers
from keras.optimizers import Adam

import keras.backend as K


class LSTMClassifier:
    def __init__(self, input_shape, num_classes,filters=128, lstm_units=64, dropout=0.3, learning_rate=0.001):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.filters = filters
        self.model = self.build_model()

    def build_model(self):
        # model = Sequential([
        #     Input(shape=self.input_shape),
        #     # Masking(mask_value=0.0),
        #     LSTM(self.lstm_units,return_sequences=True),
        #     LSTM(128),
        #     Dropout(self.dropout),
        #     Dense(self.num_classes, activation='softmax')
        # ])

        # Set global seeds for reproducibility
        GLOBAL_SEED = 42
        tf.random.set_seed(GLOBAL_SEED)

        # Define initializer functions with global seed
        he_init = initializers.HeNormal(seed=GLOBAL_SEED)
        glorot_init = initializers.GlorotUniform(seed=GLOBAL_SEED)
        orthogonal_init = initializers.Orthogonal(seed=GLOBAL_SEED)

        model = Sequential([
            Input(shape=self.input_shape),
            LayerNormalization(),

            Conv1D(64, 5, padding='same', activation='relu', kernel_initializer=he_init),
            Conv1D(64 * 2, 3, padding='same', activation='relu', kernel_initializer=he_init),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2, seed=GLOBAL_SEED),

            Bidirectional(LSTM(self.lstm_units, return_sequences=True,
                               kernel_initializer=glorot_init,
                               recurrent_initializer=orthogonal_init,
                               recurrent_dropout=0.2)),

            # MultiHeadAttention(num_heads=4, key_dim=self.lstm_units),
            # GlobalAveragePooling1D(),

            Dense(64, activation='relu', kernel_regularizer=regularizers.L2(0.001)),
            # BatchNormalization(),
            Dropout(self.dropout, seed=GLOBAL_SEED),

            Dense(self.num_classes, activation='softmax', kernel_regularizer=regularizers.L2(0.01))
        ])

        model.compile(optimizer=Adam(learning_rate=self.learning_rate),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, callbacks=None):
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks
        )
        return history

    def evaluate(self, X, y):
        return self.model.evaluate(X, y)

    def predict(self, X):
        return self.model.predict(X)