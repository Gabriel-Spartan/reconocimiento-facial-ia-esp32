"""
prueba_camara.py (script temporal de prueba en vivo)

Activa la cámara web, detecta rostros con Haar Cascade (rectos e inclinados
probando rotaciones 0°, ±20° y ±35°), endereza el recorte, aplica el mismo
preprocesamiento (64x64 gris + equalizeHist + [0, 1]) y clasifica en tiempo real.

Dibuja un recuadro con el color y nombre de cada persona:
  0: No Autorizado       -> Rojo
  1: Gabriel Llerena     -> Verde
  2: Paul Hurtado        -> Morado
  3: Erick Aguilar       -> Azul
  4: Maybelline Navarro  -> Blanco

Uso:
    .venv/bin/python src/prueba_camara.py
    .venv/bin/python src/prueba_camara.py --modelo svm
    .venv/bin/python src/prueba_camara.py --modelo cnn

Presiona 'q', ESC o cierra la ventana con X para salir.
"""

import argparse
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import joblib
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
TAMANO = 64
ANGULOS_PRUEBA = [0, 20, -20, 35, -35]

# (Nombre en pantalla, Color BGR para OpenCV)
CLASES_INFO = {
    0: ("No Autorizado", (0, 0, 255)),          # Rojo
    1: ("Gabriel Llerena", (0, 255, 0)),        # Verde
    2: ("Paul Hurtado", (255, 0, 180)),         # Morado
    3: ("Erick Aguilar", (255, 0, 0)),          # Azul
    4: ("Maybelline Navarro", (255, 255, 255)), # Blanco
}

MODELOS = {
    "rf": RAIZ / "models" / "random_forest_rostro.joblib",
    "svm": RAIZ / "models" / "svm_rostro.joblib",
    "knn": RAIZ / "models" / "knn_rostro.joblib",
    "arbol": RAIZ / "models" / "arbol_rostro.joblib",
    "cnn": RAIZ / "models" / "cnn_rostro.keras",
}


def cargar_modelo(clave: str):
    ruta = MODELOS[clave]
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {ruta}")
    if clave == "cnn":
        import tensorflow as tf
        return tf.keras.models.load_model(ruta), True
    return joblib.load(ruta), False


def predecir(modelo, es_cnn: bool, rostro_norm: np.ndarray) -> tuple[int, float]:
    if es_cnn:
        probs = modelo.predict(rostro_norm[np.newaxis, ..., np.newaxis], verbose=0)[0]
        clase = int(np.argmax(probs))
        return clase, float(probs[clase])

    vector = rostro_norm.reshape(1, -1)
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(vector)[0]
        clase = int(np.argmax(probs))
        return clase, float(probs[clase])
    return int(modelo.predict(vector)[0]), 1.0


def detectar_rostros_con_rotacion(
    gris: np.ndarray, detector: cv2.CascadeClassifier
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Devuelve una lista de (rostro_64x64_enderecado, esquinas_en_frame_original).
    Primero prueba a 0°; si no detecta rostro, prueba rotaciones ±20° y ±35°.
    """
    h_img, w_img = gris.shape
    centro = (w_img / 2.0, h_img / 2.0)

    for angulo in ANGULOS_PRUEBA:
        if angulo == 0:
            img_busqueda = gris
            M_inv = None
        else:
            M = cv2.getRotationMatrix2D(centro, angulo, 1.0)
            img_busqueda = cv2.warpAffine(gris, M, (w_img, h_img))
            M_inv = cv2.getRotationMatrix2D(centro, -angulo, 1.0)

        rostros = detector.detectMultiScale(img_busqueda, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(rostros) == 0:
            continue

        resultados = []
        for (x, y, w, h) in rostros:
            recorte = cv2.resize(img_busqueda[y : y + h, x : x + w], (TAMANO, TAMANO))
            recorte = cv2.equalizeHist(recorte).astype(np.float32) / 255.0

            esquinas = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
            if M_inv is not None:
                ones = np.ones((4, 1), dtype=np.float32)
                esquinas = (np.hstack([esquinas, ones]) @ M_inv.T).astype(np.int32)
            else:
                esquinas = esquinas.astype(np.int32)

            resultados.append((recorte, esquinas))
        return resultados

    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba en vivo con cámara web.")
    parser.add_argument("--modelo", choices=MODELOS.keys(), default="rf", help="Modelo a usar (default: rf)")
    parser.add_argument("--camara", type=int, default=0, help="Índice de la cámara (default: 0)")
    args = parser.parse_args()

    print(f"Cargando modelo '{args.modelo}'...")
    modelo, es_cnn = cargar_modelo(args.modelo)
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {args.camara}.")

    titulo = f"Prueba Camara - Modelo: {args.modelo.upper()} (q o X para salir)"
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    print("Cámara activa. Presiona 'q', ESC o cierra la ventana con X para salir.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detecciones = detectar_rostros_con_rotacion(gris, detector)

        for rostro_norm, esquinas in detecciones:
            clase_id, confianza = predecir(modelo, es_cnn, rostro_norm)
            nombre, color = CLASES_INFO[clase_id]
            etiqueta = f"{nombre} ({confianza * 100:.0f}%)"

            cv2.polylines(frame, [esquinas], isClosed=True, color=color, thickness=2)
            x_min = int(esquinas[:, 0].min())
            y_min = int(esquinas[:, 1].min())
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_texto = max(y_min - 10, th + 6)
            cv2.rectangle(frame, (x_min, y_texto - th - 6), (x_min + tw + 6, y_texto + 4), (0, 0, 0), -1)
            cv2.putText(frame, etiqueta, (x_min + 3, y_texto), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow(titulo, frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27) or cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
