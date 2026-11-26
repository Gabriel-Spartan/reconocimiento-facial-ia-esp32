"""
01_construir_dataset.py

Organiza el dataset crudo COMPLETO en data/raw/:
1. Copia los frames .jpg de las 4 personas autorizadas desde videos/.
2. Enlaza (symlinks, sin duplicar GB en disco) TODAS las imágenes de sesiones
   adicionales ubicadas en data/raw/data/ (solo Erick, Gabriel, Maybelline y Paul;
   ignora _prepared u otras personas).
3. Descarga hasta 5,000 imágenes de distintas personas de LFW en data/raw/no_autorizado/.
"""

from pathlib import Path
import random
import shutil

import cv2
import kagglehub

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_VIDEOS = RAIZ / "videos"
CARPETA_RAW = RAIZ / "data" / "raw"
CARPETA_EXTRA = CARPETA_RAW / "data"

PERSONAS = [
    "gabriel_llerena",
    "paul_hurtado",
    "erick_aguilar",
    "maybelline_navarro",
]
PREFIJOS_EXTRA = {
    "gabriel": "gabriel_llerena",
    "erick": "erick_aguilar",
    "mayb": "maybelline_navarro",
    "paul": "paul_hurtado",
}
EXTENSIONES = {".jpg", ".jpeg", ".png"}
MAX_NO_AUTORIZADO = 5000
SEMILLA = 42
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def limpiar_imagenes(carpeta: Path) -> None:
    """Elimina imágenes y enlaces previos de una carpeta para evitar duplicados."""
    for archivo in carpeta.iterdir():
        if archivo.is_symlink() or (archivo.is_file() and archivo.suffix.lower() in EXTENSIONES):
            archivo.unlink()


def copiar_autorizados() -> None:
    """Copia en data/raw/ los frames de las 4 personas autorizadas desde videos/."""
    for persona in PERSONAS:
        origen = CARPETA_VIDEOS / persona
        destino = CARPETA_RAW / persona
        destino.mkdir(parents=True, exist_ok=True)
        limpiar_imagenes(destino)

        imagenes = sorted(p for p in origen.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)
        for img in imagenes:
            shutil.copy2(img, destino / img.name)

        print(f"  {persona:<20}: {len(imagenes)} imágenes desde videos/")


def integrar_todas_sesiones_extra() -> None:
    """Enlaza con symlinks todas las imágenes de sesiones extra en data/raw/data/."""
    if not CARPETA_EXTRA.exists():
        return

    print("\nEnlazando TODAS las imágenes de data/raw/data/ (sin duplicar espacio en disco)...")
    contadores = {p: 0 for p in PERSONAS}

    for subcarpeta in sorted(CARPETA_EXTRA.iterdir()):
        if not subcarpeta.is_dir() or subcarpeta.name.startswith("_"):
            continue

        nombre_lower = subcarpeta.name.lower()
        persona_destino = None
        for prefijo, persona in PREFIJOS_EXTRA.items():
            if nombre_lower.startswith(prefijo):
                persona_destino = persona
                break
        if persona_destino is None:
            print(f"  Omitida carpeta ajena: {subcarpeta.name}")
            continue

        imgs = sorted(p for p in subcarpeta.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONES)
        destino = CARPETA_RAW / persona_destino

        for img_path in imgs:
            contadores[persona_destino] += 1
            enlace = destino / f"{persona_destino}_extra_{contadores[persona_destino]:05d}{img_path.suffix.lower()}"
            enlace.symlink_to(img_path.resolve())

        print(f"  {subcarpeta.name:<18} -> {persona_destino:<20} (+{len(imgs)} imágenes)")


def descargar_no_autorizados() -> None:
    """Descarga hasta 5,000 rostros distintos de LFW con kagglehub en data/raw/no_autorizado/."""
    destino = CARPETA_RAW / "no_autorizado"
    destino.mkdir(parents=True, exist_ok=True)
    existentes = [p for p in destino.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES]
    if len(existentes) >= MAX_NO_AUTORIZADO:
        print(f"\n  no_autorizado       : {len(existentes)} imágenes ya presentes.")
        return

    print(f"\nDescargando hasta {MAX_NO_AUTORIZADO} personas distintas de LFW con kagglehub...")
    path_lfw = Path(kagglehub.dataset_download("jessicali9530/lfw-dataset"))
    print("Path to dataset files:", path_lfw)

    por_persona: dict[str, Path] = {}
    for img_path in sorted(path_lfw.rglob("*.jpg")):
        carpeta_persona = img_path.parent.name
        if carpeta_persona not in por_persona:
            por_persona[carpeta_persona] = img_path

    candidatas = list(por_persona.values())
    random.Random(SEMILLA).shuffle(candidatas)
    limpiar_imagenes(destino)

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    guardadas = 0
    for i, img_path in enumerate(candidatas, 1):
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
        shutil.copy2(img_path, destino / f"no_autorizado_{guardadas:04d}.jpg")
        if guardadas % 500 == 0:
            print(f"    no_autorizado: {guardadas}/{MAX_NO_AUTORIZADO} revisadas ({i} procesadas)...")

    print(f"  no_autorizado       : {guardadas} imágenes -> {destino}")


def main() -> None:
    """Ejecuta el armado completo del dataset crudo y muestra el total por clase."""
    print("Copiando imágenes de personas autorizadas...")
    copiar_autorizados()
    integrar_todas_sesiones_extra()
    descargar_no_autorizados()

    print("\nResumen total en data/raw/:")
    for clase in ["no_autorizado", *PERSONAS]:
        total = len([p for p in (CARPETA_RAW / clase).iterdir() if p.suffix.lower() in EXTENSIONES])
        print(f"  {clase:<20}: {total} imágenes")


if __name__ == "__main__":
    main()
