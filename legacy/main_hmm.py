###  main.txt
import gc
import os
import json
import pickle
import uuid
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import Counter
from src.preprocessing.normalizer import Normalizer
from src.utils.utils import GenericTools
from sklearn.preprocessing import LabelEncoder
from src.postprocessing.postprocessing import PillIntakeEvaluator
# from src.postprocessing.postprocessing2 import PillIntakeEvaluator
from src.utils.annotation_utils import save_gesture_sequence_confusion_matrix, plot_training_history, save_classification_report, save_confusion_matrix, save_roc_curve
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras import backend as K


# MLflow
import mlflow
import mlflow.keras


os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def run(config_name, experiment_name, dataset_filename):
    K.clear_session()
    gc.collect()

    # Python built-in random
    random.seed(42)

    # NumPy random
    np.random.seed(42)

    # TensorFlow random
    tf.random.set_seed(42)

    # (Optional) Hash seed for deterministic hashing (important for shuffling ops)
    os.environ["PYTHONHASHSEED"] = str(42)

    # If using GPU, reset memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    config_path = f'conf/{config_name}'
    EXPERIMENT_ID = str(uuid.uuid4())

    with open(config_path) as f:
        config = json.load(f)

    # Configurações
    TARGET_LENGTH = config['model']['frame_length']
    VAL_SIZE = config['training_params']['validation_size']
    TEST_SIZE = config['training_params']['test_size']
    EPOCHS = config['training_params']['epochs']
    BATCH_SIZE = config['training_params']['batch_size']
    PATIENCE = config['training_params']['patience']
    CHECKPOINT_PATH = 'best_model.keras'
    RECORDS_PATH = '../training_records.pkl'
    SEED = config['training_params']['seed']

    # === MLflow: experimento e autolog ===
    exp_name = experiment_name #config.get("mlflow", {}).get("experiment_name", "GestureLSTM")
    # mlflow.set_tracking_uri("http://mlflow-server.local:5000")
    mlflow.set_experiment(exp_name)
    mlflow.keras.autolog(log_models=True)

    tools = GenericTools()
    tools.set_global_determinism(seed=SEED)

    with mlflow.start_run(run_name=EXPERIMENT_ID):



        #Input/Output Data
        config_io = config['io']
        # PATH_DATA = os.path.join(config_io['input_path'],config_io['filename'])
        PATH_DATA = os.path.join(config_io['input_path'],dataset_filename)
        OUTPUT_PATH = os.path.join(config_io['output_path'],EXPERIMENT_ID)
        tools.create_folder(OUTPUT_PATH)

        # df_meta = pd.read_csv(path_annotations, index_col=[0])
        df = pd.read_csv(PATH_DATA, index_col=[0])
        print('Before Drop Samples', df.shape)
        drop_trials = config["drop_samples"]
        df = df[~df.Hash.isin(drop_trials)]
        print('After Drop Samples', df.shape)

        # Pré-processamento

        # Instanciar preprocessor
        ProcessorClass = tools.load_class(config["processor_class"])
        processor = ProcessorClass(**config["processor_params"],experiment_id=EXPERIMENT_ID)

        # Criar sequências compostas
        gesture_sequence = ["G5" ,"G1", "G5", "G5", "G2", "G5", "G5", "G3", "G5", "G5", "G4", "G5"]
        composite_sequences = processor.create_sequences(df, gesture_sequence, seed=42)

        # Plotar uma sequência como exemplo

        train_sequence, test_sequence = GenericTools.train_test_split_sequences(composite_sequences, test_ratio=0.2)
        print(f'Num. of Train Sequences: {len(train_sequence)} | Num. of Test Sequences: {len(test_sequence)}')

        processor.plot_sequence_with_gestures(train_sequence[0], title='Train Sequence')
        processor.plot_sequence_with_gestures(test_sequence[0], title='Test Sequence')

        # Gerar janelas

        X_train_wd, y_train_wd = processor.create_windows(train_sequence, frame_length=TARGET_LENGTH, overlap=config["processor_params"]['overlap'])
        X_test_wd, y_test_wd = processor.create_windows(test_sequence, frame_length=TARGET_LENGTH, overlap=config["processor_params"]["overlap"])

        if config['filter']['execute']:
            X_train_wd = tools.apply_butterworth_filter(X_train_wd, config['filter']['params'])
            X_test_wd = tools.apply_butterworth_filter(X_test_wd, config['filter']['params'])


        if config['normalizer']['execute']:
            normalizer = Normalizer(method=config['normalizer']['mode'])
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

        # Salva sequencia de teste (X, y)
        with open(os.path.join(OUTPUT_PATH,'test_data_tcn.pkl'), 'wb') as f:
            pickle.dump({'X_test': X_test_wd, 'y_test': y_test}, f)


        # Instanciar modelo
        model_module = config["model"]["module"]
        model_class = config["model"]["class_name"]
        ModelClass = tools.load_class(f"{model_module}.{model_class}")
        model_params = {
            k: v for k, v in config["model"].items()
            if k not in ["class_name", "module", "frame_length"]
        }
        print(f'input_shape={X_train.shape[1:]}, num_classes={y_train.shape[1]}')
        model = ModelClass(input_shape=(TARGET_LENGTH,6), num_classes=y_train.shape[1], **model_params)


        early_stop = EarlyStopping(
            monitor='val_accuracy',  # ou 'val_accuracy'
            patience=config["training_params"]["patience"],  # número de épocas sem melhoria antes de parar
            restore_best_weights=True,
            verbose=1
        )
        checkpoint = ModelCheckpoint(os.path.join(OUTPUT_PATH,CHECKPOINT_PATH),
                                     monitor='val_accuracy',
                                     save_best_only=True,
                                     mode='max',
                                     verbose=1)
        history = model.train(X_train, y_train, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[checkpoint, early_stop])

        # Predições
        y_pred = model.predict(X_test_wd)

        # Métrica extra (teste): acurácia por sequência
        y_pred_lbl = np.argmax(y_pred, axis=1)
        y_true_lbl = np.argmax(y_test, axis=1)
        test_acc = (y_pred_lbl == y_true_lbl).mean().item()
        mlflow.log_metric("test_accuracy", float(test_acc))

        mlflow.log_params({
            "TARGET_LENGTH": TARGET_LENGTH,
            "VAL_SIZE": VAL_SIZE,
            "TEST_SIZE": TEST_SIZE,
            "EPOCHS": EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
            "PATIENCE": PATIENCE,
            "frame_length": config['model']['frame_length'],
            "lstm_units": config['model']['lstm_units'],
            "filters": config['model']['filters'],
            "dropout": config['model']['dropout'],
            "filter": config['filter'],
            "normalizer": config['normalizer'],
            "input_features": config['processor_params']['features'],
            "input_shape": X_train.shape[1:],
            "n_classes": y_train.shape[1],
        })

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
        if config['normalizer']['execute']:
            training_records.update({'normalizer':{'params': normalizer.params,
                                                   'method': normalizer.method}})
        if config['filter']['execute']:
            training_records.update({'filter':config['filter']['params']})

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


        print(f"[INFO] Iniciando pos - processamento")

        X_val, y_val = training_records['validation']
        X_test = training_records['x_test']
        y_test = training_records['y_test']
        y_pred = training_records['y_pred']
        labels = training_records['labels']
        history = training_records['history']
        sequences = training_records["raw_test_sequence"]
        normalizer_parameters = training_records.get('normalizer', None)
        filter_parameters = training_records.get('filter', None)
        print('Normalizer Parameters: {}'.format(normalizer_parameters))
        if normalizer_parameters is not None:
            normalizer = Normalizer(**normalizer_parameters)
            # mean = np.array(normalizer_parameters["mean"])
            # std = np.array(normalizer_parameters["std"])
            # print("Mean:", mean, "Std:", std)

        tools = GenericTools()

        plot_training_history(history, output_path=OUTPUT_PATH)
        save_classification_report(y_test,y_pred,labels, path=OUTPUT_PATH)
        save_confusion_matrix(y_test,y_pred,labels, path=OUTPUT_PATH)
        save_roc_curve(y_test,y_pred,labels, path=OUTPUT_PATH)

        # Creating Testing Sequences and Predicting

        gesture_confidence = {
            ("G1", "G2", "G3", "G4"): 1.0,
            ("G1", "G2", "G4"): 0.8,
            ("G1", "G2", "G3"): 0.6,
            ("G1", "G2"): 0.5,
            ("G1", "G3"): 0.3,
            ("G1", "G4"): 0.2,
        }

        rule = {
            0: 'G1',
            1: 'G2',
            2: 'G3',
            3: 'G4',
            4: 'G5',
            5: 'T',
        }


        cols = ['timestamp', 'acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z', 'time_sec', 'Gesto', 'Hash']
        sequence_conf_list = [
            {'sequence': ['G5', 'G1', 'G5', 'G5', 'G2', 'G5', 'G5', 'G3', 'G5'], 'target': ('G1', 'G2', 'G3'),
             'confidence': 0.1},
            {'sequence': ['G5', 'G1', 'G5', 'G5', 'G2', 'G5', 'G5', 'G4', 'G5'], 'target': ('G1', 'G2', 'G4'),
             'confidence': 0.5},
            {'sequence': ['G5', 'G1', 'G5', 'G5', 'G2', 'G5'], 'target': ('G1', 'G2'), 'confidence': 0.5},
            {'sequence': ['G5', 'G1', 'G5', 'G5', 'G3', 'G5'], 'target': ('G1', 'G3'), 'confidence': 0.5},
            {'sequence': ['G5', 'G1', 'G5', 'G5', 'G4', 'G5'], 'target': ('G1', 'G4'), 'confidence': 0.5}]

        all_sequences = []
        evaluator = PillIntakeEvaluator(gesture_confidence)
        for i in np.arange(len(sequences)):
            df_seq = sequences[i][cols]
            subsequence = tools.create_subsequences(df_seq, sequence_conf_list)
            subsequence.append((df_seq, ('G1', 'G2', 'G3', 'G4'), 1))
            all_sequences = all_sequences + subsequence

        target_sequences = []
        predicted_sequences = []
        for seq in all_sequences:
            try:
                X, y = processor.create_windows([seq[0]], frame_length=TARGET_LENGTH)
                if filter_parameters is not None:
                    X = tools.apply_butterworth_filter(X, filter_parameters)
                if normalizer_parameters is not None:
                    X = normalizer.transform(X)
                pred = model.predict(X)
                y_pred_class = np.argmax(pred, axis=-1)
                results = evaluator.evaluate([rule[i] for i in y_pred_class], window_size=30) # Postprocessing 1

                confidence_results = [(i.get('confidence'), i.get('matched_rule')) for i in results]
                # Count the occurrences of each tuple
                tuple_counts = Counter(confidence_results)
                most_common_tuple = max(tuple_counts, key=tuple_counts.get)
                if (seq[1] != None) and (most_common_tuple[1] != None):
                    target_sequences.append(seq[1])
                    predicted_sequences.append(most_common_tuple[1])
            except Exception as e:
                print(e)
        sequence_accuracy = tools.accuracy_score(target_sequences, predicted_sequences)
        print('Accuracy Score: ', tools.accuracy_score(target_sequences, predicted_sequences))

        save_gesture_sequence_confusion_matrix(target_sequences, predicted_sequences, path=OUTPUT_PATH)
        mlflow.log_metric("sequence_accuracy", sequence_accuracy)
        mlflow.log_artifact(OUTPUT_PATH)
        print(f"[INFO] Fim Experimento:  {EXPERIMENT_ID}")


if __name__ == "__main__":
    print(':)')

    main_config_path = '../conf/old_conf/main5.json'

    with open(main_config_path) as f:
        main_config = json.load(f)

    print(main_config)
    runs = main_config['runs']
    # runs = runs[0:1]
    # print(runs)
    for run_config in runs:
        run(run_config, experiment_name=main_config['experiment_name'], dataset_filename=main_config['dataset_filename'])



