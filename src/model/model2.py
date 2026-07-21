# model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Masking
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, Dropout, Dense
from tensorflow.keras.layers import SpatialDropout1D, Add, Lambda, TimeDistributed
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K


class GestureClassifier:
    def __init__(self, input_shape, num_classes, lstm_units=128, dropout=0.3, learning_rate=0.001):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model = self.build_model()

    def build_model(self):
        model = Sequential([
            Input(shape=self.input_shape),
            Masking(mask_value=0.0),
            LSTM(self.lstm_units),
            Dropout(self.dropout),
            Dense(self.num_classes, activation='softmax')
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



def temporal_block(x, n_filters, kernel_size, dilation_rate, dropout):
    conv1 = Conv1D(filters=n_filters,
                   kernel_size=kernel_size,
                   dilation_rate=dilation_rate,
                   padding='causal')(x)
    norm1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(norm1)
    drop1 = SpatialDropout1D(dropout)(act1)

    conv2 = Conv1D(filters=n_filters,
                   kernel_size=kernel_size,
                   dilation_rate=dilation_rate,
                   padding='causal')(drop1)
    norm2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(norm2)
    drop2 = SpatialDropout1D(dropout)(act2)

    # Residual connection
    if x.shape[-1] != drop2.shape[-1]:
        x = Conv1D(n_filters, kernel_size=1, padding='same')(x)

    out = Add()([x, drop2])
    return Activation('relu')(out)


class TCNGestureClassifier:
    def __init__(self, input_shape, num_classes, n_blocks=4, n_filters=64, kernel_size=3, dropout=0.2, learning_rate=0.001):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.n_blocks = n_blocks
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model = self.build_model()

    def build_model(self):
        inputs = Input(shape=self.input_shape)  # e.g. (frame_length, 6)
        x = inputs

        for i in range(self.n_blocks):
            x = temporal_block(x,
                               n_filters=self.n_filters,
                               kernel_size=self.kernel_size,
                               dilation_rate=2**i,
                               dropout=self.dropout)

        outputs = TimeDistributed(Dense(self.num_classes, activation='softmax'))(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=self.learning_rate),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, callbacks=None):
        return self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks
        )

    def evaluate(self, X, y):
        return self.model.evaluate(X, y)

    def predict(self, X):
        return self.model.predict(X)