import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
import numpy as np
import scipy.io
from sklearn.preprocessing import LabelEncoder


class Dataset:

    def __init__(self):
        self.n_users = None
        self.n_movies = None # Id Max Value
        pass

    def load_dataset(self,path):
        return scipy.io.loadmat(path)
    
    def convert_shape(self, data):
        x = data[:,0:151]
        y = data[:,151:302]
        z = data[:,302:453]
        return np.dstack([x,y,z])
    
    def get_labels(self, data, col_idx):
        return data[:, col_idx]
    
        


    def encode_classes(self,target_array):
        y_label = LabelEncoder().fit_transform(target_array)
        # Converting the label into a matrix form
        y_enc = tf.keras.utils.to_categorical(y_label)
        return y_enc, y_label
    
    def split_dataset(self, X_input, y_input, split_size, random_st):
        X_train, X_test, y_train, y_test = train_test_split(X_input, y_input, test_size=split_size, random_state=random_st)
        return X_train, X_test, y_train, y_test
    