import gc
import os
import sys
import json
import pickle
import uuid
import random
from pathlib import Path

# Allow this script to import ``src`` and resolve project files after being
# moved under scripts/, even when launched from another working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import Counter
from src.preprocessing.normalizer import Normalizer
from src.utils.utils import GenericTools
from sklearn.preprocessing import LabelEncoder
from src.postprocessing.postprocessing import PillIntakeEvaluator
# from src.postprocessing.postprocessing2 import PillIntakeEvaluator
from src.postprocessing.post_hmm import run_hmm_and_episode_detection
from src.utils.annotation_utils import save_gesture_sequence_confusion_matrix, plot_training_history, save_classification_report, save_confusion_matrix, save_roc_curve
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras import backend as K
from src.utils.generate_runs import generate_runs
from src.utils.aux_metrics import evaluate_multiclass_metrics
from tqdm import tqdm

tf.keras.config.disable_interactive_logging()


# MLflow
import mlflow
import mlflow.keras

def map_gestures(sequence):
    mapping = {
        0: 'G1',
        1: 'G2',
        2: 'G3',
        3: 'G4',
        4: 'G5'
    }
    return [mapping[x] for x in sequence]

def get_unique_gestures(sequence, remove_label='G5'):
    """
    Remove duplicatas consecutivas e, opcionalmente, remove um rótulo
    específico do resultado final (por padrão, G5).
    """
    mapped = map_gestures(sequence)

    unique_sequence = []
    previous = None

    for gesture in mapped:
        if gesture != previous:
            unique_sequence.append(gesture)
            previous = gesture

    if remove_label is not None:
        unique_sequence = tuple(g for g in unique_sequence if g != remove_label)

    return unique_sequence

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def run(config):
    K.clear_session()
    gc.collect()

    ### Creates Unique Identifier
    EXPERIMENT_ID = str(uuid.uuid4())
    base_config = config['config']
    EXPERIMENT_NAME = base_config['mlflow']['experiment_name']
    # Configurations
    SIGNAL_SIZE = len(base_config['processor_params']['features'])
    TARGET_LENGTH = base_config['model']['frame_length']
    VAL_SIZE = base_config['training_params']['validation_size']
    # TEST_SIZE = base_config['training_params']['test_size']
    EPOCHS = base_config['training_params']['epochs']
    BATCH_SIZE = base_config['training_params']['batch_size']
    # PATIENCE = base_config['training_params']['patience']
    CHECKPOINT_PATH = 'best_model.keras'
    RECORDS_PATH = 'training_records.pkl'
    SEED = base_config['training_params']['seed']

    # === MLflow: experimento e autolog ===
    # mlflow.set_tracking_uri("http://mlflow-server.local:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.keras.autolog(log_models=True)

    tools = GenericTools()
    tools.set_global_determinism(seed=SEED)

    with mlflow.start_run(run_name=EXPERIMENT_ID):

        #Input/Output Data
        config_io = base_config['io']
        # PATH_DATA = os.path.join(config_io['input_path'],config_io['filename'])
        PATH_DATA = PROJECT_ROOT / config_io['input_path'] / config_io['filename']
        OUTPUT_PATH = PROJECT_ROOT / config_io['output_path'] / EXPERIMENT_ID
        tools.create_folder(OUTPUT_PATH)

        # df_meta = pd.read_csv(path_annotations, index_col=[0])
        df = pd.read_csv(PATH_DATA, index_col=[0])
        print('Before Drop Samples', df.shape)
        drop_trials = config.get("drop_samples",None)
        if drop_trials is not None:
            df = df[~df.Hash.isin(drop_trials)]
            print('After Drop Samples', df.shape)

        # Pré-processamento

        # Instanciar preprocessor
        ProcessorClass = tools.load_class(base_config["processor_class"])
        processor = ProcessorClass(**base_config["processor_params"],experiment_id=EXPERIMENT_ID)

        # Criar sequências compostas
        gesture_sequence = ["G5" ,"G1", "G5", "G5", "G2", "G5", "G5", "G3", "G5", "G5", "G4", "G5"]
        composite_sequences = processor.create_sequences(df, gesture_sequence, seed=SEED)

        # Plotar uma sequência como exemplo

        train_sequence, test_sequence = GenericTools.train_test_split_sequences(composite_sequences, test_ratio=0.2)
        print(f'Num. of Train Sequences: {len(train_sequence)} | Num. of Test Sequences: {len(test_sequence)}')

        # processor.plot_sequence_with_gestures(train_sequence[0], title='Train Sequence')
        # processor.plot_sequence_with_gestures(test_sequence[0], title='Test Sequence')

        # Gerar janelas

        X_train_wd, y_train_wd = processor.create_windows(train_sequence, frame_length=TARGET_LENGTH, overlap=base_config["processor_params"]['overlap'])
        X_test_wd, y_test_wd = processor.create_windows(test_sequence, frame_length=TARGET_LENGTH, overlap=base_config["processor_params"]["overlap"])

        if base_config['filter']['execute']:
            X_train_wd = tools.apply_butterworth_filter(X_train_wd, base_config['filter']['params'])
            X_test_wd = tools.apply_butterworth_filter(X_test_wd, base_config['filter']['params'])

        if base_config['normalizer']['execute']:
            normalizer = Normalizer(method=base_config['normalizer']['mode'])
            X_train_wd = normalizer.fit_transform(X_train_wd)
            X_test_wd = normalizer.transform(X_test_wd)

        print(f'Num. of Train Windows: {len(X_train_wd)} | Num. of Test Windows: {len(X_test_wd)}')

        # Codificação dos labels
        encoder = LabelEncoder()
        y_train_int = encoder.fit_transform(y_train_wd)
        y_test_raw = encoder.fit_transform(y_test_wd)

        # Split dos dados
        X_train, X_val, y_train_raw, y_val_raw = tools.split_dataset(X_train_wd, y_train_int,VAL_SIZE,SEED)

        # One-hot por frame
        num_classes = len(encoder.classes_)
        y_train = tools.categorical_labels(y_train_raw, TARGET_LENGTH, num_classes, mode='single')
        y_val   = tools.categorical_labels(y_val_raw, TARGET_LENGTH, num_classes, mode='single')
        y_test  = tools.categorical_labels(y_test_raw, TARGET_LENGTH, num_classes, mode='single')

        # # Salva sequencia de teste (X, y)
        # with open(os.path.join(OUTPUT_PATH,'test_data_tcn.pkl'), 'wb') as f:
        #     pickle.dump({'X_test': X_test_wd, 'y_test': y_test}, f)


        # Instanciar modelo
        model_module = base_config["model"]["module"]
        model_class = base_config["model"]["class_name"]
        ModelClass = tools.load_class(f"{model_module}.{model_class}")
        model_params = {
            k: v for k, v in base_config["model"].items()
            if k not in ["class_name", "module", "frame_length"]
        }
        print(f'input_shape={X_train.shape[1:]}, num_classes={y_train.shape[1]}')

        model = ModelClass(input_shape=(TARGET_LENGTH,SIGNAL_SIZE), num_classes=y_train.shape[1], **model_params)

        early_stop = EarlyStopping(
            monitor='val_accuracy',  # ou 'val_accuracy'
            patience=base_config["training_params"]["patience"],  # número de épocas sem melhoria antes de parar
            restore_best_weights=True,
            verbose=1
        )
        checkpoint = ModelCheckpoint(os.path.join(OUTPUT_PATH,CHECKPOINT_PATH),
                                     monitor='val_accuracy',
                                     save_best_only=True,
                                     mode='max')
        history = model.train(X_train, y_train, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[checkpoint, early_stop])


        # Predições
        y_pred = model.predict(X_test_wd)

        # Métrica extra (teste): acurácia por sequência
        y_pred_lbl = [np.argmax(i) for i in y_pred] #np.argmax(y_pred, axis=1)
        y_true_lbl = [np.argmax(i) for i in y_test] #np.argmax(y_test, axis=1)
        output_metrics_test = evaluate_multiclass_metrics(y_true_lbl, y_pred_lbl)
        # test_acc = (y_pred_lbl == y_true_lbl).mean().item()
        mlflow.log_metrics(output_metrics_test)

        mlflow.log_params(config['combo'])

        # Salvar resultados
        training_records = {
            'validation': (X_val, y_val),
            'history': history.history,
            'raw_test_sequence': test_sequence,
            'x_test': X_test_wd,
            'y_test': y_test,
            'y_pred': y_pred,
            'labels': encoder.classes_,

        }
        if base_config['normalizer']['execute']:
            training_records.update({'normalizer':{'params': normalizer.params,
                                                   'method': normalizer.method}})
        if base_config['filter']['execute']:
            training_records.update({'filter':base_config['filter']['params']})

        with open(os.path.join(OUTPUT_PATH, RECORDS_PATH), 'wb') as f:
            pickle.dump(training_records, f)

        # --- Exportar para TFLite ---
        tflite_model_path = os.path.join(OUTPUT_PATH,"gesture_classifier.tflite")
        print("[INFO] Exportando modelo para TensorFlow Lite...")

        best_model = tf.keras.models.load_model(os.path.join(OUTPUT_PATH,CHECKPOINT_PATH))
        converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False  # ESSENCIAL
        tflite_model = converter.convert()

        with open(tflite_model_path, "wb") as f:
            f.write(tflite_model)

        print(f"[INFO] Modelo exportado com sucesso para {tflite_model_path}")
        mlflow.log_artifact(OUTPUT_PATH)
        print(f"[INFO] Fim Experimento:  {EXPERIMENT_ID}")


if __name__ == "__main__":
    print(':)')

    main_config_path = PROJECT_ROOT / 'conf' / 'main.json'

    with open(main_config_path) as f:
        main_config = json.load(f)

    print(main_config)

    runs = generate_runs(
        str(PROJECT_ROOT / main_config['base_config']),
        str(PROJECT_ROOT / main_config['sweep_config']),
    )



    for run_config in tqdm(runs):
        run(run_config)
