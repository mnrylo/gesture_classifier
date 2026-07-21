# export_tflite_cpu.py
import os
# 1) Oculte GPU ANTES de importar TF
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import tensorflow as tf

# 2) Ajuste estes parâmetros para bater com seu treino
TARGET_LENGTH = 200  # ou 400, conforme seu caso
NUM_FEATURES  = 6
NUM_CLASSES   = 5
BEST_WEIGHTS  = "best_weights.h5"        # salvaremos os pesos do modelo treinado
TFLITE_OUT    = "gesture_classifier.tflite"

# 3) Recrie a MESMA arquitetura, mas com caminho CPU garantido
from src.model.model2 import GestureClassifier

# constrói o wrapper
wrapper = GestureClassifier(
    input_shape=(TARGET_LENGTH, NUM_FEATURES),
    num_classes=NUM_CLASSES,
    lstm_units=64,
    dropout=0.3,
    learning_rate=0.001
)

# --- FORÇA NÃO-cuDNN: recria a camada LSTM com recurrent_dropout>0 ----
# Reconstroi um modelo idêntico, mas trocando a LSTM interna
from tensorflow.keras import layers, models, optimizers

inp = layers.Input(shape=(TARGET_LENGTH, NUM_FEATURES))
x = layers.Masking(mask_value=0.0)(inp)
# qualquer valor >0 já desabilita cuDNN
x = layers.LSTM(64, recurrent_dropout=0.1, return_sequences=False)(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(NUM_CLASSES, activation="softmax")(x)

cpu_model = models.Model(inp, out)
cpu_model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 4) Carregue os pesos treinados
cpu_model.load_weights(BEST_WEIGHTS)

# (opcional) sanidade rápida
_ = cpu_model.predict(np.zeros((1, TARGET_LENGTH, NUM_FEATURES), dtype=np.float32))

# 5) Converter p/ TFLite só com builtins
converter = tf.lite.TFLiteConverter.from_keras_model(cpu_model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_model = converter.convert()

with open(TFLITE_OUT, "wb") as f:
    f.write(tflite_model)

print(f"[OK] Exportado TFLite sem cuDNN -> {TFLITE_OUT}")
