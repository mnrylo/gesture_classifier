import os
import json
import random
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
# from keras.src.backend.jax.random import dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from src.preprocessing.preprocessing2 import GesturePreprocessor
from src.model.model2 import GestureClassifier

# MLflow
import mlflow
import mlflow.keras




def set_seeds(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_global_determinism(seed):
    set_seeds(seed=seed)

    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)

# Divisão personalizada
def split_dataset(X, y, val_size, test_size, seed=42):
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test

EPOCHS = 50

def run(config_path='conf/main4.json'):

    with open(config_path) as f:
        config = json.load(f)

    # Configurações
    TARGET_LENGTH = config.get("model", {}).get("frame_length", 300)
    VAL_SIZE = config.get("training_params", {}).get("validation_size", 0.15)
    TEST_SIZE = config.get("training_params", {}).get("test_size", 0.15)
    EPOCHS = config.get("training_params", {}).get("epochs", 50)
    BATCH_SIZE = config.get("training_params", {}).get("batch_size", 32)
    SEED = config.get("training_params", {}).get("seed", 42)
    CHECKPOINT_PATH = 'best_model.keras'
    RECORDS_PATH = '../training_records.pkl'


    # === MLflow: experimento e autolog ===
    exp_name = config.get("mlflow", {}).get("experiment_name", "GestureLSTM")
    mlflow.set_experiment(exp_name)
    mlflow.set_experiment("GestureLSTM")
    mlflow.keras.autolog(log_models=True)

    with mlflow.start_run(run_name="lstm_run"):
        # params básicos
        mlflow.log_params({
            "TARGET_LENGTH": TARGET_LENGTH,
            "VAL_SIZE": VAL_SIZE,
            "TEST_SIZE": TEST_SIZE,
            "EPOCHS": EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
        })
        mlflow.set_tags({"pipeline": "lstm_sequence"})

        set_global_determinism(seed=SEED)
        path_annotations = '../data/anotacoes.csv'
        path_data = '../data/dados_anotados.csv'

        df_meta = pd.read_csv(path_annotations, index_col=[0])
        df_raw  = pd.read_csv(path_data, index_col=[0])

        # Pré-processamento
        preprocessor = GesturePreprocessor(target_length=TARGET_LENGTH)
        segments = preprocessor.extract_segments(df_raw)
        # segments = preprocessor.remove_drift(segments)
        # segments = preprocessor.normalize_zscore(segments)

        X = np.array([s[0] for s in segments])
        y = np.array([s[1] for s in segments])

        # Split
        X_train, X_val, X_test, y_train_raw, y_val_raw, y_test_raw = split_dataset(
            X, y, VAL_SIZE, TEST_SIZE
        )

        # Labels
        encoder = LabelEncoder()
        y_all = np.concatenate([y_train_raw, y_val_raw, y_test_raw])
        encoder.fit(y_all)

        y_train = to_categorical(encoder.transform(y_train_raw))
        y_val   = to_categorical(encoder.transform(y_val_raw))
        y_test  = to_categorical(encoder.transform(y_test_raw))

        # Modelo
        print(f'input_shape={X.shape[1:]}, num_classes={y_train.shape[1]}')
        model = GestureClassifier(input_shape=(TARGET_LENGTH, 6),
                                  num_classes=y_train.shape[1],
                                  dropout=config["model"]["dropout"],
                                  lstm_units=config["model"]["lstm_units"],)

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=config.get("training_params", {}).get("patience", 5),
            restore_best_weights=True,
            verbose=1
        )
        checkpoint = ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )

        history = model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[checkpoint, early_stop]
        )

        # Predições no teste
        y_pred = model.predict(X_test)

        # Métrica extra (teste): acurácia por sequência
        y_pred_lbl = np.argmax(y_pred, axis=1)
        y_true_lbl = np.argmax(y_test, axis=1)
        test_acc = (y_pred_lbl == y_true_lbl).mean().item()
        mlflow.log_metric("test_accuracy", float(test_acc))

        # Salvar histórico e dados para depuração posterior
        training_records = {
            'validation': (X_val, y_val),
            'history': history.history,
            'x_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred,
            'labels': encoder.classes_
        }
        with open(RECORDS_PATH, 'wb') as f:
            pickle.dump(training_records, f)
        mlflow.log_artifact(RECORDS_PATH)

        # --- Exportar para TFLite ---
        tflite_model_path = "gesture_classifier.tflite"

        mlflow.log_artifact(CHECKPOINT_PATH)
        mlflow.log_artifact(tflite_model_path)

        print("[INFO] Exportando modelo para TensorFlow Lite...")

        # 1) Carrega o melhor modelo (que está com cuDNN) e salva apenas os PESOS
        best_model = tf.keras.models.load_model(CHECKPOINT_PATH)
        tmp_weights_path = "best.weights.h5"
        best_model.save_weights(tmp_weights_path)


        #!python export_tflite_cpu.py
        #
        # # 2) Desliga GPU para garantir grafo CPU (não-cuDNN)
        # try:
        #     tf.config.set_visible_devices([], 'GPU')  # oculta todas as GPUs
        #     print("[INFO] GPU oculta para exportação; usando kernels CPU.")
        # except Exception as e:
        #     print(f"[WARN] Não foi possível ocultar GPU: {e}")
        #
        # # 3) Reconstrói o MESMO modelo em CPU e carrega os pesos
        #
        # cpu_model_wrapper = GestureClassifier(input_shape=(TARGET_LENGTH, 6), num_classes=y_train.shape[1])
        # cpu_model = cpu_model_wrapper.model
        # cpu_model.load_weights(tmp_weights_path)
        #
        # # (opcional) verificação rápida de forward pass no CPU_model antes de converter
        # # _ = cpu_model.predict(np.zeros((1, TARGET_LENGTH, 6), dtype=np.float32))
        #
        # # 4) Converte o modelo CPU para TFLite (sem cuDNN no grafo)
        # converter = tf.lite.TFLiteConverter.from_keras_model(cpu_model)
        # # Em geral, não precisamos de SELECT_TF_OPS aqui; se você usa Masking e LSTM "pura", TFLITE_BUILTINS deve bastar.
        # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        #
        # # Se ainda assim houver erro de TensorList (não é o seu caso agora), você poderia cair para SELECT_TF_OPS:
        # # converter.target_spec.supported_ops = [
        # #     tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS
        # # ]
        # # converter._experimental_lower_tensor_list_ops = False
        #
        # tflite_model = converter.convert()
        # with open(tflite_model_path, "wb") as f:
        #     f.write(tflite_model)
        #
        # print(f"[INFO] Modelo exportado com sucesso para {tflite_model_path}")

if __name__ == "__main__":
    print(':)')
    run()



