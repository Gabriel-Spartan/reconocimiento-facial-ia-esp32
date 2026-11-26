"""
02_preprocesar.py

Preprocesa TODAS las imágenes (.jpg/.jpeg/.png) de data/raw/:
1. Detección y recorte facial ÚNICAMENTE con YuNet (cv2.FaceDetectorYN),
   alineando horizontalmente el rostro con la posición de los ojos (geometría OpenCV).
2. Conversión a escala de grises, redimensionado a 64x64 px y equalizeHist.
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
YUNET_PATH = RAIZ / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"

CLASES = [
    "no_autorizado",
    "gabriel_llerena",
    "paul_hurtado",
    "erick_aguilar",
    "maybelline_navarro",
]
EXTENSIONES = {".jpg", ".jpeg", ".png"}
TAMANO = 64
MAX_LADO_YUNET = 640
SEMILLA = 42


def recortar_rostro_yunet(img_bgr: np.ndarray, face: np.ndarray) -> np.ndarray | None:
    """Alinea el rostro por el ángulo de los ojos (OpenCV) y recorta a 64x64 gris."""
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
    return cv2.equalizeHist(cv2.resize(gris, (TAMANO, TAMANO)))


def detectar_y_recortar(img_bgr: np.ndarray, detector) -> np.ndarray | None:
    """Detecta el rostro más grande con YuNet y devuelve su recorte alineado 64x64."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > MAX_LADO_YUNET:
        escala = MAX_LADO_YUNET / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * escala), int(h * escala)))
        h, w = img_bgr.shape[:2]

    detector.setInputSize((w, h))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None

    face = max(faces, key=lambda f: f[2] * f[3])
    return recortar_rostro_yunet(img_bgr, face)


def aumentar_imagen(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aplica volteo horizontal, rotación leve y cambio de brillo para Data Augmentation."""
    out = img.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    angulo = float(rng.uniform(-8.0, 8.0))
    M = cv2.getRotationMatrix2D((TAMANO / 2, TAMANO / 2), angulo, 1.0)
    out = cv2.warpAffine(out, M, (TAMANO, TAMANO), borderMode=cv2.BORDER_REFLECT_101)
    factor = float(rng.uniform(0.85, 1.15))
    out = np.clip(out.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(out)


def balancear_train(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Iguala todas las clases en Train al tamaño de la mayor usando Data Augmentation."""
    rng = np.random.default_rng(SEMILLA)
    conteos = [int(np.sum(y_train == i)) for i in range(len(CLASES))]
    objetivo = max(conteos)
    print(f"\nBalanceando Train a {objetivo} imágenes por clase...")

    X_nuevas = list(X_train)
    y_nuevas = list(y_train)

    for clase_id in range(len(CLASES)):
        indices = np.where(y_train == clase_id)[0]
        faltantes = objetivo - len(indices)
        for _ in range(max(0, faltantes)):
            idx = int(rng.choice(indices))
            X_nuevas.append(aumentar_imagen(X_train[idx], rng))
            y_nuevas.append(clase_id)

    X_bal = np.array(X_nuevas, dtype=np.uint8)
    y_bal = np.array(y_nuevas, dtype=np.int64)
    orden = rng.permutation(len(y_bal))
    return X_bal[orden], y_bal[orden]


def main() -> None:
    """Recorta los rostros, divide 70/15/15 estratificado, balancea Train y guarda dataset.npz."""
    if not YUNET_PATH.exists():
        raise FileNotFoundError(f"No se encontró YuNet en: {YUNET_PATH}")

    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.7, 0.3, 5000)
    imagenes = []
    etiquetas = []

    print("Detectando y recortando rostros con YuNet (64x64 gris + equalizeHist)...")
    for clase_id, nombre in enumerate(CLASES):
        carpeta = CARPETA_RAW / nombre
        rutas = sorted(p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)
        ok_count = 0
        for i, ruta in enumerate(rutas, 1):
            img = cv2.imread(str(ruta))
            if img is None:
                continue
            rostro = detectar_y_recortar(img, detector)
            if rostro is not None:
                imagenes.append(rostro)
                etiquetas.append(clase_id)
                ok_count += 1
            if i % 500 == 0:
                print(f"    {nombre}: {i}/{len(rutas)} procesadas ({ok_count} rostros válidos)...")
        print(f"  [{clase_id}] {nombre:<20}: {ok_count}/{len(rutas)} rostros válidos")

    X = np.array(imagenes, dtype=np.uint8)
    y = np.array(etiquetas, dtype=np.int64)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEMILLA
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEMILLA
    )

    print("\nDistribución ANTES de Data Augmentation:")
    for nombre_split, ys in [("Train (70%)", y_train), ("Val   (15%)", y_val), ("Test  (15%)", y_test)]:
        conteos = [int(np.sum(ys == i)) for i in range(len(CLASES))]
        print(f"  {nombre_split}: total={len(ys):5d} -> por clase {conteos}")

    X_train, y_train = balancear_train(X_train, y_train)
    conteos_aug = [int(np.sum(y_train == i)) for i in range(len(CLASES))]
    print(f"Train DESPUÉS de Data Augmentation: total={len(y_train)} -> por clase {conteos_aug}")

    SALIDA_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SALIDA_NPZ,
        X_train=X_train.astype(np.float32) / 255.0,
        y_train=y_train,
        X_val=X_val.astype(np.float32) / 255.0,
        y_val=y_val,
        X_test=X_test.astype(np.float32) / 255.0,
        y_test=y_test,
        clases=np.array(CLASES),
    )
    print(f"\nDataset preprocesado (solo YuNet recorte 64x64) guardado en: {SALIDA_NPZ}")


if __name__ == "__main__":
    main()
