"""
03_cnn.py

Entrena y evalúa una Red Neuronal Convolucional (CNN) ligera en TensorFlow/Keras:
- Entrada 2D: imágenes 64x64x1 normalizadas en [0, 1].
- Arquitectura: 2 bloques Conv2D + MaxPooling2D, Flatten, Dense(64), Dropout y Dense(5, softmax).
- Usa EarlyStopping sobre el conjunto de Validación (15%).
- Mide el tiempo de entrenamiento (.fit()) con time.perf_counter().
- Evalúa Accuracy y F1-Score en Test (15%).
- Guarda el modelo en models/cnn_rostro.keras y sus métricas en models/resultados.json.
"""

import json
import os
from pathlib import Path
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

RAIZ = Path(__file__).resolve().parent.parent
DATASET_NPZ = RAIZ / "data" / "processed" / "dataset.npz"
MODELO_PATH = RAIZ / "models" / "cnn_rostro.keras"
RESULTADOS_JSON = RAIZ / "models" / "resultados.json"
SEMILLA = 42


def guardar_resultado(nombre: str, datos: dict) -> None:
    """Guarda o actualiza las métricas del modelo en models/resultados.json."""
    resultados = {}
    if RESULTADOS_JSON.exists():
        resultados = json.loads(RESULTADOS_JSON.read_text(encoding="utf-8"))
    resultados[nombre] = datos
    RESULTADOS_JSON.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Construye y entrena la CNN propia en TensorFlow/Keras con EarlyStopping y evalúa en Test."""
    tf.keras.utils.set_random_seed(SEMILLA)

    data = np.load(DATASET_NPZ, allow_pickle=True)
    clases = list(data["clases"])
    num_clases = len(clases)

    # Mantener estructura espacial 2D: (N, 64, 64, 1)
    X_train = data["X_train"][..., np.newaxis]
    y_train = data["y_train"]
    X_val = data["X_val"][..., np.newaxis]
    y_val = data["y_val"]
    X_test = data["X_test"][..., np.newaxis]
    y_test = data["y_test"]

    modelo = models.Sequential(
        [
            layers.Input(shape=(64, 64, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_clases, activation="softmax"),
        ]
    )

    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    print("Entrenando CNN (TensorFlow/Keras)...")
    inicio = time.perf_counter()
    historia = modelo.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=25,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )
    tiempo_entrenamiento = time.perf_counter() - inicio
    epocas_ejecutadas = len(historia.history["loss"])

    # Evaluación en Test (15%)
    probs = modelo.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"\n=== Resultados CNN ({epocas_ejecutadas} épocas) en Test ===")
    print(f"Accuracy:               {acc:.4f}")
    print(f"F1-Score (macro):       {f1_macro:.4f}")
    print(f"F1-Score (weighted):    {f1_weighted:.4f}")
    print(f"Tiempo entrenamiento:   {tiempo_entrenamiento:.4f} s\n")
    print(classification_report(y_test, y_pred, target_names=clases, digits=4))

    MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(MODELO_PATH)
    guardar_resultado(
        "CNN",
        {
            "epocas": epocas_ejecutadas,
            "accuracy": round(float(acc), 4),
            "f1_macro": round(float(f1_macro), 4),
            "f1_weighted": round(float(f1_weighted), 4),
            "tiempo_entrenamiento_s": round(float(tiempo_entrenamiento), 6),
            "archivo_modelo": str(MODELO_PATH.relative_to(RAIZ)),
        },
    )
    print(f"Modelo guardado en: {MODELO_PATH}")


if __name__ == "__main__":
    main()
