"""
05_sistema_led.py

Nodo de Procesamiento IA (Laptop Fedora):
- Lee video sin lag usando un hilo lector que conserva siempre el último frame.
- Rota automáticamente 90° en sentido horario cuando usa IP Webcam (celular de pie).
- Detecta y alinea múltiples rostros con YuNet + clasifica con SFace/CNN.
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
SFACE_PATH = RAIZ / "models" / "pretrained" / "face_recognition_sface_2021dec.onnx"
TAMANO_IMG = 64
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
        while self.activo:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame

    def leer_ultimo(self) -> np.ndarray | None:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def cerrar(self) -> None:
        self.activo = False
        self.hilo.join(timeout=1.0)
        self.cap.release()


def cargar_modelo(clave: str):
    ruta = MODELOS[clave]
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {ruta}")
    if clave == "cnn":
        import tensorflow as tf
        return tf.keras.models.load_model(ruta), True
    return joblib.load(ruta), False


def predecir(modelo, es_cnn: bool, reconocedor, alineado_bgr: np.ndarray) -> tuple[int, float]:
    if es_cnn:
        gris = cv2.cvtColor(alineado_bgr, cv2.COLOR_BGR2GRAY)
        rostro = cv2.equalizeHist(cv2.resize(gris, (TAMANO_IMG, TAMANO_IMG))).astype(np.float32) / 255.0
        probs = modelo.predict(rostro[np.newaxis, ..., np.newaxis], verbose=0)[0]
        clase = int(np.argmax(probs))
        return clase, float(probs[clase])

    emb = reconocedor.feature(alineado_bgr).reshape(1, -1).astype(np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(emb)[0]
        clase = int(np.argmax(probs))
        return clase, float(probs[clase])
    return int(modelo.predict(emb)[0]), 1.0


def _enviar_http_sync(esp32_ip: str, comando: str) -> None:
    base = esp32_ip if esp32_ip.startswith("http") else f"http://{esp32_ip}"
    url = f"{base.rstrip('/')}/estado?c={comando}"
    try:
        with urlopen(url, timeout=1.5) as resp:
            cuerpo = resp.read().decode("utf-8", errors="ignore").strip()
        print(f"[ESP32] GET {url} -> '{cuerpo}'")
    except (URLError, TimeoutError, OSError) as e:
        print(f"[ESP32] Error enviando '{comando}' a {url}: {e}")


def enviar_http_esp32(esp32_ip: str | None, comando: str, esperar: bool = False) -> None:
    if not esp32_ip:
        return
    if esperar:
        _enviar_http_sync(esp32_ip, comando)
    else:
        threading.Thread(target=_enviar_http_sync, args=(esp32_ip, comando), daemon=True).start()


def main() -> None:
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
    reconocedor = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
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
                    x, y, w, h = face[:4].astype(int)
                    alineado = reconocedor.alignCrop(frame, face)
                    clase_id, confianza = predecir(modelo, es_cnn, reconocedor, alineado)

                    if clase_id != 0 and confianza < args.umbral:
                        clase_id = 0
                    if comando_frame is None:
                        comando_frame = str(clase_id)

                    nombre, color = CLASES_INFO[clase_id]
                    etiqueta = f"{nombre} ({confianza * 100:.0f}%)"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    y_texto = max(y - 10, th + 6)
                    cv2.rectangle(frame, (x, y_texto - th - 6), (x + tw + 6, y_texto + 4), (0, 0, 0), -1)
                    cv2.putText(frame, etiqueta, (x + 3, y_texto), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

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
