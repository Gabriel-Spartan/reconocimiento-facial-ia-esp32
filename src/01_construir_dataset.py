"""
01_construir_dataset.py

Organiza el dataset crudo en data/raw/:
1. Copia los frames .jpg de las 4 personas autorizadas desde videos/.
2. Descarga LFW con kagglehub y copia 200 imágenes de distintas personas
   (con rostro detectable por Haar Cascade) en data/raw/no_autorizado/.
"""

from pathlib import Path
import random
import shutil

import cv2
import kagglehub

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_VIDEOS = RAIZ / "videos"
CARPETA_RAW = RAIZ / "data" / "raw"

PERSONAS = [
    "gabriel_llerena",
    "paul_hurtado",
    "erick_aguilar",
    "maybelline_navarro",
]
MAX_NO_AUTORIZADO = 200
SEMILLA = 42
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def copiar_autorizados() -> None:
    for persona in PERSONAS:
        origen = CARPETA_VIDEOS / persona
        destino = CARPETA_RAW / persona
        destino.mkdir(parents=True, exist_ok=True)

        for img_vieja in destino.glob("*.jpg"):
            img_vieja.unlink()

        imagenes = sorted(origen.glob("*.jpg"))
        for img in imagenes:
            shutil.copy2(img, destino / img.name)

        print(f"  {persona}: {len(imagenes)} imágenes -> {destino}")


def descargar_no_autorizados() -> None:
    print("\nDescargando dataset LFW con kagglehub...")
    path_lfw = Path(kagglehub.dataset_download("jessicali9530/lfw-dataset"))
    print("Path to dataset files:", path_lfw)

    # Tomar una imagen por cada persona distinta dentro de LFW
    por_persona: dict[str, Path] = {}
    for img_path in sorted(path_lfw.rglob("*.jpg")):
        carpeta_persona = img_path.parent.name
        if carpeta_persona not in por_persona:
            por_persona[carpeta_persona] = img_path

    candidatas = list(por_persona.values())
    random.Random(SEMILLA).shuffle(candidatas)

    destino = CARPETA_RAW / "no_autorizado"
    destino.mkdir(parents=True, exist_ok=True)
    for img_vieja in destino.glob("*.jpg"):
        img_vieja.unlink()

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    guardadas = 0

    for img_path in candidatas:
        if guardadas >= MAX_NO_AUTORIZADO:
            break
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(rostros) == 0:
            continue

        guardadas += 1
        shutil.copy2(img_path, destino / f"no_autorizado_{guardadas:03d}.jpg")

    print(f"  no_autorizado: {guardadas} imágenes -> {destino}")


def main() -> None:
    print("Copiando imágenes de personas autorizadas...")
    copiar_autorizados()
    descargar_no_autorizados()
    print("\nDataset crudo listo en data/raw/.")


if __name__ == "__main__":
    main()
