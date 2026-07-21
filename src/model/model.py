import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential

class Model():
    def __init__(self,conf):
        pass
    
    def create_model(self,input_shape, output_shape):
        model = Sequential([
            keras.layers.Input(shape=input_shape),
            keras.layers.LSTM(128, activation='sigmoid', return_sequences=True),
            keras.layers.Dropout(0.15),
            keras.layers.LSTM(256, activation='sigmoid'),  
            keras.layers.Dense(output_shape, activation='softmax')
        ])
        
        return model
    

