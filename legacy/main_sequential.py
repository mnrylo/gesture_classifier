import os
import json
import uuid
import importlib
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical
from src.utils.utils import GenericTools
from src.preprocessing.normalizer import Normalizer


# MLflow
import mlflow
import mlflow.keras

CHECKPOINT_PATH = 'best_model_tcn.keras'

def load_class(full_path: str):
    module_path, class_name = full_path.rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def split_dataset(X, y, val_size, seed=42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, stratify=y, random_state=seed)
    return X_train, X_val, y_train, y_val

def expand_labels(y_raw, frame_length, num_classes):
    y_expanded = np.repeat(y_raw[:, np.newaxis], frame_length, axis=1)
    return to_categorical(y_expanded, num_classes=num_classes)

def run(config_path='conf/config.json'):
    EXPERIMENT_ID = str(uuid.uuid4())


    tools = GenericTools()
    with open(config_path) as f:
        config = json.load(f)

    # IO Config
    CONFIG_IO = config['IO']
    DATA_PATH = CONFIG_IO['input_path']
    OUTPUT_PATH = os.path.join(CONFIG_IO['output_path'],EXPERIMENT_ID)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # PROCESSOR CLASS
    PROCESSOR_CONFIG = config['PROCESSOR']
    ProcessorClass = load_class(PROCESSOR_CONFIG["processor_class"])
    processor = ProcessorClass(**PROCESSOR_CONFIG["processor_params"])

    #MODEL CONFIG
    CONFIG_MODEL = config['MODEL']

    #TRAINING CONFIG

    TRAINING_CONFIG = config['TRAINING']


    # === MLflow: experimento e autolog ===
    exp_name = config.get("mlflow", {}).get("experiment_name", "GestureTCN")
    mlflow.set_experiment(exp_name)
    mlflow.keras.autolog(log_models=True)

    with mlflow.start_run(run_name=EXPERIMENT_ID):
        # tags/params do job

        # loga params principais
        mlflow.log_params({
            "seed": TRAINING_CONFIG["seed"],
            "val_size": TRAINING_CONFIG["validation_size"],
            "epochs": TRAINING_CONFIG["epochs"],
            "batch_size": TRAINING_CONFIG["batch_size"],
            "frame_length": CONFIG_MODEL["frame_length"],
        })
        # também loga hiperparâmetros do modelo (exceto chaves de controle)
        for k, v in CONFIG_MODEL.items():
            if k not in ["class_name", "module"]:
                mlflow.log_param(f"model.{k}", v)

        # Seeds
        seed = TRAINING_CONFIG["seed"]
        tf.random.set_seed(seed); np.random.seed(seed)

        # Dados
        df = pd.read_csv(DATA_PATH)
        print('Before Drop Samples',df.shape)
        drop_trials = config["drop_samples"]
        df = df[~df.Hash.isin(drop_trials)]
        print('After Drop Samples', df.shape)


        # Sequências compostas
        gesture_sequence = ["G1", "G5", "G2", "G5", "G3", "G5", "G4"]
        composite_sequences = processor.create_sequences(df, gesture_sequence, seed=seed)

        train_sequence, test_sequence = GenericTools.train_test_split_sequences(composite_sequences, test_ratio=0.2)
        print(f'Num. of Train Sequences: {len(train_sequence)} | Num. of Test Sequences: {len(test_sequence)}')


        # Janelas
        frame_length = CONFIG_MODEL["frame_length"]
        X_train_wd, y_train_wd = processor.create_windows(train_sequence, frame_length=frame_length)
        X_test_wd,  y_test_wd  = processor.create_windows(test_sequence,  frame_length=frame_length)

        print(f'Num. of Train Windows: {len(X_train_wd)} | Num. of Test Windows: {len(X_test_wd)}')

        # Labels
        encoder = LabelEncoder()
        y_train_int = encoder.fit_transform(y_train_wd)
        y_test_raw  = encoder.transform(y_test_wd)

        # Split
        X_train, X_val, y_train_raw, y_val_raw = split_dataset(
            X_train_wd, y_train_int,
            TRAINING_CONFIG["validation_size"],
            seed
        )

        #Normalize
        if PROCESSOR_CONFIG.get('normalizer', None):
            normalizer = Normalizer(method=PROCESSOR_CONFIG["normalizer"])

            X_train = normalizer.fit_transform(X_train)
            X_val = normalizer.transform(X_val)
            X_test_wd = normalizer.transform(X_test_wd)

            # Salvar parâmetros para embarcar
            norm_params = normalizer.params
            print(norm_params)



        # One-hot por frame
        num_classes = len(encoder.classes_)
        print('Number of Classes', num_classes)
        y_train = expand_labels(y_train_raw, frame_length, num_classes)
        y_val   = expand_labels(y_val_raw,   frame_length, num_classes)
        y_test  = expand_labels(y_test_raw,  frame_length, num_classes)

        # Salva conjunto de teste (artifact)
        with open(os.path.join(OUTPUT_PATH,'test_data_tcn.pkl'), 'wb') as f:
            pickle.dump({'X_test': X_test_wd, 'y_test': y_test}, f)
        mlflow.log_artifact('../test_data_tcn.pkl')

        # Modelo
        model_module = CONFIG_MODEL["module"]
        model_class  = CONFIG_MODEL["class_name"]
        ModelClass   = load_class(f"{model_module}.{model_class}")

        model_params = {k: v for k, v in CONFIG_MODEL.items()
                        if k not in ["class_name", "module", "frame_length"]}

        model = ModelClass(input_shape=X_train_wd.shape[1:], num_classes=num_classes, **model_params)

        # Callbacks
        callbacks = [ModelCheckpoint(os.path.join(OUTPUT_PATH,CHECKPOINT_PATH), monitor='val_accuracy', save_best_only=True)]
        if TRAINING_CONFIG["early_stop"]:
            callbacks.append(EarlyStopping(monitor='val_accuracy', patience=TRAINING_CONFIG["patience"], restore_best_weights=True))

        # Treino (métricas/params/model serão logados pelo autolog)
        history = model.train(X_train, y_train, X_val, y_val,
                              epochs=TRAINING_CONFIG["epochs"],
                              batch_size=TRAINING_CONFIG["batch_size"],
                              callbacks=callbacks)

        # Predição no teste
        y_pred = model.predict(X_test_wd)

        # Métrica extra: acurácia média por frame no teste
        y_pred_lbl = np.argmax(y_pred, axis=-1)
        y_true_lbl = np.argmax(y_test, axis=-1)
        test_frame_acc = (y_pred_lbl == y_true_lbl).mean()
        mlflow.log_metric("test_frame_accuracy", float(test_frame_acc))

        # Salva registros e loga
        training_records = {
            'validation': (X_val, y_val),
            'history': history.history,
            'raw_test_sequence': test_sequence,
            'normalizer':{
                'parameters': norm_params,
                'mode': PROCESSOR_CONFIG["normalizer"],
            },
            'x_test': X_test_wd,
            'y_test': y_test,
            'y_pred': y_pred,
            'labels': encoder.classes_.tolist()
        }
        with open(os.path.join(OUTPUT_PATH,'training_records_tcn.pkl'), 'wb') as f:
            pickle.dump(training_records, f)

        # Exporta TFLite
        tflite_model_path = os.path.join(OUTPUT_PATH,"gesture_classifier_tcn.tflite")
        print("[INFO] Exportando modelo para TensorFlow Lite...")

        best_model = tf.keras.models.load_model(os.path.join(OUTPUT_PATH,CHECKPOINT_PATH))
        converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()
        with open(tflite_model_path, "wb") as f:
            f.write(tflite_model)

        # Loga artefatos-chave
        mlflow.log_artifacts(OUTPUT_PATH)


        print("[INFO] Pipeline finalizado com sucesso!")
        # (o autolog já registra o modelo Keras; se quiser ainda pode registrar manualmente artefatos extras)
        # mlflow.keras.log_model(best_model, artifact_path="keras_model")
        # mlflow.log_dict(config, "run_config.json")


if __name__ == "__main__":
    run()
