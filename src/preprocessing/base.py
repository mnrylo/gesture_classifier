
import os
import sys
import numpy as np
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from scipy.interpolate import CubicSpline
from scipy.interpolate import interp1d
from scipy import signal
from copy import deepcopy
from scipy.signal import butter, filtfilt, sosfiltfilt

import math 

import matplotlib.pyplot as plt

class TimeSeriesHandler:

    def __init__(self):
        self.view = None
        self.window_elem_qtd = 0
        pass

    def crop_signal(self, data, start, end):
        output_data = data.query(f'timestamp> {start} and timestamp< {end}')
        return output_data


    # def load_signal(self, data:pd.DataFrame, subject:int, movement:int):
    #     df_movement_by_sub = data.query(f'movement == {movement} and subject == {subject}')
    #     df_movement_by_sub.reset_index(inplace=True)
    #     return df_movement_by_sub

    def load_signal(self,data:pd.DataFrame, movement:str):
        # df = data.query(f'Gesto == {movement}')
        df = data[data.Gesto == movement]
        df.reset_index(inplace=True)
        return df
    
    def filter(self):
        pass

    def normalize(self):
        pass
    
    
    def get_segments(self, data, ws_sec=8, overlap_perc=0.75, fs=25, writable=False):
        """
            Given a vector, this function splits into windows with overlaps (taking into account the end of the slice)
        Parameters
        ----------
            ws_sec: int
                window duration in seconds
            overlap_perc: float
                overlap expressed as a percentage of the window size
            writable: boolean
                indicates if the resulting view is writable deepcopy or not
         Returns
        -------
            A view of internal time series data.
        """
        window_elem_qtd = self.sec_to_samples(ws_sec,fs)
        overlap = int(window_elem_qtd- window_elem_qtd * overlap_perc)
        shape = (data.size - window_elem_qtd + 1, window_elem_qtd)
        st = data.strides * 2
        if writable:
            view = deepcopy(np.lib.stride_tricks.as_strided(data, strides=st, shape=shape, writeable=True)
                                 [0::overlap])
        else:
            view = np.lib.stride_tricks.as_strided(data, strides=st, shape=shape, writeable=False)[0::overlap]
        return view

    def sec_to_samples(self, secs, fs):
        """
            Returns the index of secs
        Parameters
        ----------
            secs: int
                starting index for seconds in seconds
         Returns
        -------
        """
        return int(secs * fs)

    def samples_to_secs(self, samples):
        """
        Parameters
        ----------
            samples: int
                quantity of samples
         Returns
        -------
        """
        return int(samples / self.fs)


    def resample(self, estimations, new_len=None, reference=None, resampling_func='splines', round_numbers=False, input_type="y_values"):
        """
        This function will resample a given signal to a new sampling rate using a specific resampling method chosen.
        
        Parameters
        ----------
        estimations : np.array or list
            The np.array that contains the HR estimations performed by our frameworks.
        new_len : integer, optional
            The lenght to which the np.array must be resampled to.
        reference : np.array or list, optional
            Reference signal to which the estimations must be of the same length
        resampling_func : str, optional
            The resampling strategy to be used when resampling the signal.
            'splines' will use cubic spline interpolation to resample the signal.
            'interp1d' will use the scipy.signal.interp1d function to resample the signal in a linear mode
            'scipy' will use the scipy.signal.resample function to resample the signal using Fourier method
        round_numbers : bool or int
            If boolean, define if the output will be rounded to integer or not. 
                True means that the resampled estimations will be of integer type. 
                False keeps the resamples estimations as floating points.
            If integer, round the outputed estimations to round_numbers decimal places.
                Example: if round_numbers=2, the resamples estimations will be rounded to 2 decimal places.
        input_type : str
            If either the input array "estimations" is composed of y values or points
            allowed values are:
            'y_values' : the input only has y values, example: and "points"
                Examples: [2.5, 2.8, 3.0, 2.8, 3.0]
            'points' : the input has tuple as points [(1, 2), (2, 5), (3, 4), (4, 5)]

        Returns
        -------
        resampled_estimations : np.array or list, same as estimations
            The np.array estimations resampled to contain resample_to number of HR estimations.

        """
        interpolated_func = None

        # Identifying the new sampling rate
        if (new_len is None) and (reference is None):
            raise NameError('Not enough information for the resampling. Please verify the input parameters.')
        if reference is not None:
            new_len = len(reference)

        # Making sure the new_length is valid
        if new_len is not None:
            new_len = round(new_len)

        number_of_new_samples_needed = new_len - len(estimations)
        
        # No resampling needed
        if number_of_new_samples_needed == 0:
            resampled_estimations = estimations.copy()
            
        # Resampling needed
        else:

            # Defining the x values if the input type is "points"
            if input_type == "points":
                x = [i[0] for i in estimations]
            elif input_type == "y_values":
                x = np.arange(start=1, stop=len(estimations)+1, step=1)
            else:
                raise ValueError('input_type must be either "y_values" or "points".')

            # Using the scipy signal resampling
            if resampling_func == 'scipy':
                resampled_estimations = signal.resample(estimations, new_len)

            # Using the scipy signal interp1d
            elif (resampling_func == 'splines') or (resampling_func == 'interp1d'):
                resampled_estimations = list()

                new_x = np.linspace(start=x[0], stop=x[-1], num=new_len)
                
                if resampling_func == 'interp1d':
                    interpolated_func = interp1d(x, estimations)
                elif resampling_func == 'splines':
                    interpolated_func = CubicSpline(x, estimations)

                for i in range(0, new_len, 1):
                    new_value = interpolated_func(new_x[i])
                    resampled_estimations = resampled_estimations + [new_value]

            # Resampling function not defined
            else:
                raise NameError('The resampling function is not defined.')

        # Output a array with numbers, not an array of arrays
        if type(resampled_estimations[0]) is np.ndarray:
            resampled_estimations = [float(i) for i in resampled_estimations]
                
        # Round numbers if required
        if type(round_numbers) is bool:
            if round_numbers:
                resampled_estimations = [round(float(i)) for i in resampled_estimations]
        else:
            resampled_estimations = [round(float(i), round_numbers) for i in resampled_estimations]
            
        # Changing the output type to be the same as the input
        input_type = type(estimations)
        if input_type == list:
            resampled_estimations = [i for i in resampled_estimations]    
            
        elif input_type == np.ndarray:
            resampled_estimations = np.asarray(resampled_estimations, dtype=float)
        
        return resampled_estimations
    
    @staticmethod
    def filter_signal(type, signal, cutoff_freq, fs, order):

        def filter(data: np.ndarray, cutoff: float, sample_rate: float, poles: int = 5):
            sos = butter(poles, cutoff, type, fs=sample_rate, output='sos')
            filtered_data = sosfiltfilt(sos, data)
            return filtered_data
        
        filtered = filter(signal, cutoff_freq, fs, order)
        return filtered

    
    @staticmethod
    def convert_shape(data,ws,fs, input_signal=6):
        samples = ws*fs
        if input_signal==6:
            acc_x = data[:,0:samples]
            acc_y = data[:,samples:samples*2]
            acc_z = data[:,samples*2:samples*3]
            gyr_x = data[:,samples*3:samples*4]
            gyr_y = data[:,samples*4:samples*5]
            gyr_z = data[:,samples*5:samples*6]
            return np.dstack([acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z])
        else:
            acc_x = data[:,0:samples]
            acc_y = data[:,samples:samples*2]
            acc_z = data[:,samples*2:samples*3]
            return np.dstack([acc_x,acc_y,acc_z])

    
    def encode_classes(self,target_array):
        y_label = LabelEncoder().fit_transform(target_array)
        # Converting the label into a matrix form
        y_enc = tf.keras.utils.to_categorical(y_label)
        return y_enc, y_label
    
class InputFormatter:

    def __init__(self):
        pass


