"""
05_sistema_led.py

Nodo de Procesamiento IA (Laptop Fedora):
- Lee video sin lag usando un hilo lector que conserva siempre el último frame.
- Rota automáticamente 90° en sentido horario cuando usa IP Webcam (celular de pie).
- Usa YuNet ÚNICAMENTE para detectar y recortar/alinear rostros a 64x64 gris.
- Clasifica cada rostro recortado directamente con el modelo propio elegido
  (svm, cnn, rf, knn o arbol) sin redes preentrenadas de extracción de rasgos.
- Confirma el estado tras N frames consecutivos iguales y envía HTTP al ESP32
  en segundo plano (/estado?c=0..4 o X).

Uso:
    .venv/bin/python src/05_sistema_led.py --fuente http://<IP_CELULAR>:8080/video
"""

import argparse
import os
from pathlib import Path
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import joblib
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
YUNET_PATH = RAIZ / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
TAMANO = 64
MAX_ANCHO_VIDEO = 640

CLASES_INFO = {
    0: ("No Autorizado", (0, 0, 255)),          # Rojo
    1: ("Gabriel Llerena", (0, 255, 0)),        # Verde
    2: ("Paul Hurtado", (255, 0, 180)),         # Morado
    3: ("Erick Aguilar", (255, 0, 0)),          # Azul
    4: ("Maybelline Navarro", (255, 255, 255)), # Blanco
}

MODELOS = {
    "svm": RAIZ / "models" / "svm_rostro.joblib",
    "cnn": RAIZ / "models" / "cnn_rostro.keras",
    "rf": RAIZ / "models" / "random_forest_rostro.joblib",
    "knn": RAIZ / "models" / "knn_rostro.joblib",
    "arbol": RAIZ / "models" / "arbol_rostro.joblib",
}


class CamaraSinLag:
    """Lee frames en un hilo aparte y descarta los viejos para evitar retraso en IP Webcam."""

    def __init__(self, fuente: str):
        """Abre la cámara o IP Webcam y arranca el hilo lector en segundo plano."""
        origen: int | str = int(fuente) if fuente.isdigit() else fuente
        self.cap = cv2.VideoCapture(origen)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la fuente de video: {fuente}")

        self.lock = threading.Lock()
        self.frame = None
        self.activo = True
        self.hilo = threading.Thread(target=self._bucle_lectura, daemon=True)
        self.hilo.start()

    def _bucle_lectura(self) -> None:
        """Lee frames continuamente y sobrescribe el último para descartar cuadros atrasados."""
        while self.activo:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame

    def leer_ultimo(self) -> np.ndarray | None:
        """Devuelve una copia del frame más reciente capturado por la cámara."""
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def cerrar(self) -> None:
        """Detiene el hilo lector y libera la conexión de video."""
        self.activo = False
        self.hilo.join(timeout=1.0)
        self.cap.release()


def cargar_modelo(clave: str):
    """Carga el modelo entrenado (.keras o .joblib) y devuelve si corresponde a CNN."""
    ruta = MODELOS[clave]
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {ruta}")
    if clave == "cnn":
        import tensorflow as tf
        return tf.keras.models.load_model(ruta), True
    return joblib.load(ruta), False


def recortar_rostro_yunet(img_bgr: np.ndarray, face: np.ndarray) -> np.ndarray | None:
    """Alinea el rostro por los ojos detectados por YuNet y devuelve 64x64 normalizado [0, 1]."""
    rx, ry = float(face[4]), float(face[5])
    lx, ly = float(face[6]), float(face[7])
    if lx < rx:
        rx, ry, lx, ly = lx, ly, rx, ry
    angulo = float(np.degrees(np.arctan2(ly - ry, lx - rx)))

    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
    cx, cy = x + w / 2.0, y + h / 2.0
    h_img, w_img = img_bgr.shape[:2]

    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)
    rotada = cv2.warpAffine(img_bgr, M, (w_img, h_img), borderMode=cv2.BORDER_REFLECT_101)

    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(w_img, int(round(x + w)))
    y2 = min(h_img, int(round(y + h)))
    if x2 <= x1 or y2 <= y1:
        return None

    gris = cv2.cvtColor(rotada[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    rostro = cv2.equalizeHist(cv2.resize(gris, (TAMANO, TAMANO)))
    return rostro.astype(np.float32) / 255.0


def predecir(modelo, es_cnn: bool, rostro_norm: np.ndarray) -> tuple[int, float]:
    """Predice la clase y probabilidad de confianza de un rostro 64x64 normalizado."""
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


def _enviar_http_sync(esp32_ip: str, comando: str) -> None:
    """Envía la petición HTTP GET /estado?c=<comando> al servidor del ESP32."""
    base = esp32_ip if esp32_ip.startswith("http") else f"http://{esp32_ip}"
    url = f"{base.rstrip('/')}/estado?c={comando}"
    try:
        with urlopen(url, timeout=1.5) as resp:
            cuerpo = resp.read().decode("utf-8", errors="ignore").strip()
        print(f"[ESP32] GET {url} -> '{cuerpo}'")
    except (URLError, TimeoutError, OSError) as e:
        print(f"[ESP32] Error enviando '{comando}' a {url}: {e}")


def enviar_http_esp32(esp32_ip: str | None, comando: str, esperar: bool = False) -> None:
    """Despacha el comando HTTP al ESP32 en un hilo aparte para no frenar el video."""
    if not esp32_ip:
        return
    if esperar:
        _enviar_http_sync(esp32_ip, comando)
    else:
        threading.Thread(target=_enviar_http_sync, args=(esp32_ip, comando), daemon=True).start()


def main() -> None:
    """Ejecuta el bucle en vivo: lee video, detecta/clasifica rostros y actualiza los LEDs del ESP32."""
    parser = argparse.ArgumentParser(description="Reconocimiento facial en tiempo real + ESP32 HTTP.")
    parser.add_argument("--modelo", choices=MODELOS.keys(), default="svm", help="Modelo a usar (default: svm)")
    parser.add_argument(
        "--fuente",
        default="http://192.168.1.5:8080/video",
        help="URL de IP Webcam o 0 para webcam local",
    )
    parser.add_argument(
        "--esp32-ip",
        default="10.253.206.69",
        help="IP del ESP32 en el Hotspot (default: 10.253.206.69). Usa '' para desactivar.",
    )
    parser.add_argument("--frames", type=int, default=4, help="Frames consecutivos para confirmar estado (default: 4)")
    parser.add_argument("--umbral", type=float, default=0.70, help="Confianza mínima para autorizar (default: 0.70)")
    args = parser.parse_args()

    es_camara_ip = not args.fuente.isdigit()
    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.7, 0.3, 5000)
    modelo, es_cnn = cargar_modelo(args.modelo)
    cam = CamaraSinLag(args.fuente)

    titulo = f"Sistema Facial + ESP32 ({args.modelo.upper()}) - q o X para salir"
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)

    candidato = "X"
    conteo = 0
    estado_actual = None

    print(f"Sistema activo | Modelo: {args.modelo.upper()} | Fuente: {args.fuente} | ESP32: {args.esp32_ip or 'off'}")
    try:
        while True:
            frame = cam.leer_ultimo()
            if frame is None:
                time.sleep(0.01)
                continue

            if es_camara_ip:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            h_img, w_img = frame.shape[:2]
            if w_img > MAX_ANCHO_VIDEO:
                escala = MAX_ANCHO_VIDEO / w_img
                frame = cv2.resize(frame, (MAX_ANCHO_VIDEO, int(h_img * escala)))
                h_img, w_img = frame.shape[:2]

            detector.setInputSize((w_img, h_img))
            _, faces = detector.detect(frame)

            if faces is None or len(faces) == 0:
                comando_frame = "X"
            else:
                faces_ord = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                comando_frame = None
                for face in faces_ord:
                    rostro_norm = recortar_rostro_yunet(frame, face)
                    if rostro_norm is None:
                        continue

                    clase_id, confianza = predecir(modelo, es_cnn, rostro_norm)
                    if clase_id != 0 and confianza < args.umbral:
                        clase_id = 0
                    if comando_frame is None:
                        comando_frame = str(clase_id)

                    x, y, w, h = face[:4].astype(int)
                    nombre, color = CLASES_INFO[clase_id]
                    etiqueta = f"{nombre} ({confianza * 100:.0f}%)"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    y_texto = max(y - 10, th + 6)
                    cv2.rectangle(frame, (x, y_texto - th - 6), (x + tw + 6, y_texto + 4), (0, 0, 0), -1)
                    cv2.putText(frame, etiqueta, (x + 3, y_texto), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if comando_frame is None:
                    comando_frame = "X"

            if comando_frame == candidato:
                conteo += 1
            else:
                candidato = comando_frame
                conteo = 1

            if conteo >= args.frames and candidato != estado_actual:
                estado_actual = candidato
                enviar_http_esp32(args.esp32_ip, estado_actual)

            cv2.imshow(titulo, frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        enviar_http_esp32(args.esp32_ip, "X", esperar=True)
        cam.cerrar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
