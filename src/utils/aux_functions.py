import pandas as pd
import warnings
import json
from datetime import datetime
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
warnings.filterwarnings('ignore')


class defaultLoader:
    def __init__(self, cfg):
        self.data_path = cfg['data_path']
        self.fusion_path = cfg['fusion_path']
        self.output_path = cfg['output_path']

    def load_files(self):
        df = pd.read_csv(self.data_path, sep=',')
        df['ppg_avg'] = (df['GREEN1-GREEN1AMB'] + df['GREEN2-GREEN2AMB'] + df['GREEN3-GREEN3AMB'] + df[
            'GREEN4_GREEN4AMB']) / 4
        return df

    @staticmethod
    def data_znorm(df):

        for column in df.columns:
            df[column] = (df[column] - df[column].mean()) / df[
                column].std()
        return df

    def save_output(self, df_to_save):
        df_to_save.to_csv(self.output_path + 'pre/pre_data_bio.csv')

    @staticmethod
    def timestamp_generator(date_, time_, subject_):
        x = date_ + ' ' + time_
        if subject_ == 1 or subject_ == 2:
            y = datetime.timestamp(datetime.strptime(x, '%Y/%m/%d %H:%M:%S')) - 3600
        else:
            y = datetime.timestamp(datetime.strptime(x, '%Y/%m/%d %H:%M:%S'))
        return y

    def dataset_loader(self):
        print('Data Path:', self.data_path)
        df_gesture = self.load_files()
        df_gesture_norm = self.data_znorm(df_gesture)
        df_fusion = pd.read_csv(self.fusion_path, sep=',')
        df_fusion['timestamp'] = df_fusion.apply(lambda x: self.timestamp_generator(x.SystemDate, x.SystemTime, x.subject),
                                                 axis=1)
        df_fusion.drop(columns=['Unnamed: 0', 'PRS(hPa)',
                                'HR(bpm)', 'Timestamp_GPS(sec)',
                                'Latitude(deg)', 'Longitude(deg)',
                                'Altitude(m)', 'Accuracy_Horizontal(m)',
                                'Accuracy_Velocity(m)', 'Speed(km/h)'], inplace=True)
        df_fusion.reset_index(drop=True)
        df_fusion.rename(columns={"ACC_X(m/s^2)": "accx",
                                  "ACC_Y": "accy",
                                  "ACC_Z": "accz",
                                  "GYR_X(degree/sec)": "gyrx",
                                  "GYR_Y": "gyry",
                                  "GYR_Z": "gyrz"}, inplace=True)
        df_fusion.to_csv(self.output_path + 'pre/pre_data_fusion.csv')
        self.save_output(df_gesture_norm)

    def test_path(self):
        print('This is a Test')


def normalize_signals(df, method='min-max'):
    """Apply normalization to signal columns in a DataFrame."""
    signal_columns = [col for col in df.columns if any(axis in col for axis in ['acc_', 'gyr_'])]

    if method == 'min-max':
        df = data_minmax(df)
    elif method == 'z-score':
        df = data_znorm(df)
    else:
        raise ValueError("Unsupported normalization method. Use 'min-max' or 'z-score'.")
    return df


def data_znorm(df):

    for column in df.columns:
        df[column] = (df[column] - df[column].mean()) / df[column].std()
    return df

def data_minmax(df):

    for col in df.columns:
        min_val, max_val = df[col].min(), df[col].max()
        df[col] = (df[col] - min_val) / (max_val - min_val) if max_val != min_val else 0
    return df


def lowpass_filter(df, cutoff=0.1, fs=1.0, order=5):
    """Apply a low-pass filter to time-series signal columns."""

    def butter_lowpass(cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return b, a

    signal_columns = [col for col in df.columns]

    b, a = butter_lowpass(cutoff, fs, order)
    for col in signal_columns:
        df[col] = filtfilt(b, a, df[col])

    return df

def read_json(file_path):
    """Read a JSON file and return a list of dictionaries with structured data."""
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data