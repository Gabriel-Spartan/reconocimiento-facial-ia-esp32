"""
02_preprocesar.py

Preprocesa todas las imágenes de data/raw/ con el mismo pipeline:
1. Detección facial con Haar Cascade (toma el rostro más grande).
2. Escala de grises, recorte, redimensionado a 64x64 y equalizeHist.
3. Partición estratificada 70% Train / 15% Val / 15% Test (antes de augmentation).
4. Data Augmentation básico SOLO en Train para equilibrar las 5 clases.
5. Normalización a [0, 1] y guardado en data/processed/dataset.npz.
"""

from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"
SALIDA_NPZ = RAIZ / "data" / "processed" / "dataset.npz"

CLASES = [
    "no_autorizado",
    "gabriel_llerena",
    "paul_hurtado",
    "erick_aguilar",
    "maybelline_navarro",
]
TAMANO = 64
OBJETIVO_POR_CLASE_TRAIN = 200
SEMILLA = 42
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def recortar_rostro(img_bgr: np.ndarray, detector: cv2.CascadeClassifier) -> np.ndarray | None:
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rostros = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(rostros) == 0:
        return None
    # Elegir el rostro más grande detectado
    x, y, w, h = max(rostros, key=lambda r: r[2] * r[3])
    rostro = gris[y : y + h, x : x + w]
    rostro = cv2.resize(rostro, (TAMANO, TAMANO))
    return cv2.equalizeHist(rostro)


def aumentar_imagen(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    # Volteo horizontal (50%)
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    # Rotación leve entre -8 y +8 grados
    angulo = float(rng.uniform(-8.0, 8.0))
    M = cv2.getRotationMatrix2D((TAMANO / 2, TAMANO / 2), angulo, 1.0)
    out = cv2.warpAffine(out, M, (TAMANO, TAMANO), borderMode=cv2.BORDER_REFLECT_101)
    # Ajuste leve de brillo
    factor = float(rng.uniform(0.85, 1.15))
    out = np.clip(out.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(out)


def balancear_train(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEMILLA)
    X_nuevas = list(X_train)
    y_nuevas = list(y_train)

    for clase_id in range(len(CLASES)):
        indices = np.where(y_train == clase_id)[0]
        faltantes = OBJETIVO_POR_CLASE_TRAIN - len(indices)
        for _ in range(max(0, faltantes)):
            idx = int(rng.choice(indices))
            X_nuevas.append(aumentar_imagen(X_train[idx], rng))
            y_nuevas.append(clase_id)

    X_bal = np.array(X_nuevas, dtype=np.uint8)
    y_bal = np.array(y_nuevas, dtype=np.int64)
    orden = rng.permutation(len(y_bal))
    return X_bal[orden], y_bal[orden]


def main() -> None:
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    imagenes = []
    etiquetas = []

    print("Recortando rostros (64x64 gris + equalizeHist)...")
    for clase_id, nombre in enumerate(CLASES):
        carpeta = CARPETA_RAW / nombre
        rutas = sorted(carpeta.glob("*.jpg"))
        ok_count = 0
        for ruta in rutas:
            img = cv2.imread(str(ruta))
            if img is None:
                continue
            rostro = recortar_rostro(img, detector)
            if rostro is not None:
                imagenes.append(rostro)
                etiquetas.append(clase_id)
                ok_count += 1
        print(f"  [{clase_id}] {nombre:<20}: {ok_count}/{len(rutas)} rostros válidos")

    X = np.array(imagenes, dtype=np.uint8)
    y = np.array(etiquetas, dtype=np.int64)

    # Split estratificado 70% Train / 15% Val / 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEMILLA
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEMILLA
    )

    print("\nDistribución ANTES de Data Augmentation:")
    for nombre_split, ys in [("Train (70%)", y_train), ("Val   (15%)", y_val), ("Test  (15%)", y_test)]:
        conteos = [int(np.sum(ys == i)) for i in range(len(CLASES))]
        print(f"  {nombre_split}: total={len(ys):3d} -> por clase {conteos}")

    # Data Augmentation SOLO en Train
    X_train, y_train = balancear_train(X_train, y_train)
    conteos_aug = [int(np.sum(y_train == i)) for i in range(len(CLASES))]
    print(f"\nTrain DESPUÉS de Data Augmentation: total={len(y_train)} -> por clase {conteos_aug}")

    # Normalización a [0, 1] float32
    X_train_f = X_train.astype(np.float32) / 255.0
    X_val_f = X_val.astype(np.float32) / 255.0
    X_test_f = X_test.astype(np.float32) / 255.0

    SALIDA_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SALIDA_NPZ,
        X_train=X_train_f,
        y_train=y_train,
        X_val=X_val_f,
        y_val=y_val,
        X_test=X_test_f,
        y_test=y_test,
        clases=np.array(CLASES),
    )
    print(f"\nDataset preprocesado guardado en: {SALIDA_NPZ}")


if __name__ == "__main__":
    main()
