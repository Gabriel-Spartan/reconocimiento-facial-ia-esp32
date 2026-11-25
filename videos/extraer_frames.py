"""
Extrae TODOS los frames espaciados (.jpg) de un video en videos/ y los guarda
en una subcarpeta con el mismo nombre del video (o la indicada con --salida),
sin descartar rostros de perfil.

Uso:
    python videos/extraer_frames.py erick_aguilar.mp4 --cada 0.4
"""

import argparse
from pathlib import Path
import cv2

CARPETA_VIDEOS = Path(__file__).resolve().parent


def extraer_frames(nombre_video: str, cada_segundos: float = 0.4, salida_nombre: str | None = None) -> None:
    ruta_video = Path(nombre_video)
    if not ruta_video.exists():
        ruta_video = CARPETA_VIDEOS / nombre_video
    if not ruta_video.exists():
        raise FileNotFoundError(f"No se encontró el video: {nombre_video}")

    carpeta_salida = CARPETA_VIDEOS / (salida_nombre or ruta_video.stem)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ruta_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    salto = max(1, int(round(fps * cada_segundos)))

    indice = 0
    guardados = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if indice % salto == 0:
            guardados += 1
            salida = carpeta_salida / f"{ruta_video.stem}_{guardados:03d}.jpg"
            cv2.imwrite(str(salida), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        indice += 1

    cap.release()
    print(f"Video: {ruta_video.name} -> {guardados} frames guardados en {carpeta_salida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrae todos los frames espaciados .jpg de un video.")
    parser.add_argument("video", help="Nombre o ruta del video (ej. erick_aguilar.mp4)")
    parser.add_argument("--cada", type=float, default=0.4, help="Intervalo en segundos entre frames (default: 0.4)")
    parser.add_argument("--salida", default=None, help="Nombre opcional de subcarpeta de salida")
    args = parser.parse_args()

    extraer_frames(args.video, args.cada, args.salida)
