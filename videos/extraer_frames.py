"""
Extrae frames espaciados (.jpg) de un video en videos/ y los guarda
en una subcarpeta con el mismo nombre del video (solo si detecta rostro).

Uso:
    python videos/extraer_frames.py erick_aguilar.mp4
    python videos/extraer_frames.py erick_aguilar.mp4 --cada 1.0
"""

import argparse
from pathlib import Path
import cv2

CARPETA_VIDEOS = Path(__file__).resolve().parent
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def extraer_frames(nombre_video: str, cada_segundos: float = 1.0) -> None:
    ruta_video = Path(nombre_video)
    if not ruta_video.exists():
        ruta_video = CARPETA_VIDEOS / nombre_video
    if not ruta_video.exists():
        raise FileNotFoundError(f"No se encontró el video: {nombre_video}")

    carpeta_salida = CARPETA_VIDEOS / ruta_video.stem
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    cap = cv2.VideoCapture(str(ruta_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    salto = max(1, int(round(fps * cada_segundos)))

    indice = 0
    guardados = 0
    sin_rostro = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if indice % salto == 0:
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

            if len(rostros) > 0:
                guardados += 1
                salida = carpeta_salida / f"{ruta_video.stem}_{guardados:03d}.jpg"
                cv2.imwrite(str(salida), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                sin_rostro += 1

        indice += 1

    cap.release()
    print(f"Video: {ruta_video.name}")
    print(f"Frames guardados (.jpg): {guardados} -> {carpeta_salida}")
    print(f"Frames omitidos (sin rostro detectado): {sin_rostro}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrae frames .jpg de un video.")
    parser.add_argument("video", help="Nombre o ruta del video (ej. erick_aguilar.mp4)")
    parser.add_argument("--cada", type=float, default=1.0, help="Intervalo en segundos entre frames (default: 1.0)")
    args = parser.parse_args()

    extraer_frames(args.video, args.cada)
