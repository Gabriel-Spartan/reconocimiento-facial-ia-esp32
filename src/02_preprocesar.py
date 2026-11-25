"""
02_preprocesar.py

Preprocesa TODAS las imágenes de data/raw/ usando modelos preentrenados de OpenCV:
1. Detección facial con YuNet (cv2.FaceDetectorYN): soporta múltiples ángulos,
   inclinaciones y perfiles.
2. Alineación facial con SFace (alignCrop -> 112x112) usando los 5 puntos clave.
3. Genera DOS representaciones desde el mismo rostro alineado:
   - Embedding preentrenado de 128 valores (SFace) -> para KNN, Árbol, RF y SVM.
   - Imagen alineada 64x64 en gris + equalizeHist [0, 1] -> para que la CNN propia
     extraiga sus propias características.
4. Partición estratificada 70% Train / 15% Val / 15% Test (mismo split para todos).
5. Balanceo (Data Augmentation) SOLO en Train y guardado en data/processed/dataset.npz.
"""

from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"
SALIDA_NPZ = RAIZ / "data" / "processed" / "dataset.npz"
YUNET_PATH = RAIZ / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = RAIZ / "models" / "pretrained" / "face_recognition_sface_2021dec.onnx"

CLASES = [
    "no_autorizado",
    "gabriel_llerena",
    "paul_hurtado",
    "erick_aguilar",
    "maybelline_navarro",
]
EXTENSIONES = {".jpg", ".jpeg", ".png"}
TAMANO_IMG = 64
MAX_LADO_YUNET = 640
SEMILLA = 42


def normalizar_l2(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, 1e-8)


def procesar_imagen(img_bgr: np.ndarray, detector, reconocedor) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = img_bgr.shape[:2]
    if max(h, w) > MAX_LADO_YUNET:
        escala = MAX_LADO_YUNET / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * escala), int(h * escala)))
        h, w = img_bgr.shape[:2]

    detector.setInputSize((w, h))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None

    # Elegir el rostro más grande detectado
    face = max(faces, key=lambda f: f[2] * f[3])
    alineado = reconocedor.alignCrop(img_bgr, face)

    # 1. Embedding preentrenado de 128 valores (SFace)
    emb = reconocedor.feature(alineado).reshape(-1).astype(np.float32)
    emb = normalizar_l2(emb)

    # 2. Imagen alineada 64x64 gris + equalizeHist (para la CNN propia)
    gris = cv2.cvtColor(alineado, cv2.COLOR_BGR2GRAY)
    gris_64 = cv2.equalizeHist(cv2.resize(gris, (TAMANO_IMG, TAMANO_IMG)))

    return emb, gris_64


def aumentar_imagen(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    angulo = float(rng.uniform(-6.0, 6.0))
    M = cv2.getRotationMatrix2D((TAMANO_IMG / 2, TAMANO_IMG / 2), angulo, 1.0)
    out = cv2.warpAffine(out, M, (TAMANO_IMG, TAMANO_IMG), borderMode=cv2.BORDER_REFLECT_101)
    factor = float(rng.uniform(0.85, 1.15))
    out = np.clip(out.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(out)


def balancear_train(
    X_emb_tr: np.ndarray, X_img_tr: np.ndarray, y_tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEMILLA)
    conteos = [int(np.sum(y_tr == i)) for i in range(len(CLASES))]
    objetivo = max(conteos)
    print(f"\nBalanceando Train a {objetivo} muestras por clase...")

    embs = list(X_emb_tr)
    imgs = list(X_img_tr)
    ys = list(y_tr)

    for clase_id in range(len(CLASES)):
        indices = np.where(y_tr == clase_id)[0]
        faltantes = objetivo - len(indices)
        for _ in range(max(0, faltantes)):
            idx = int(rng.choice(indices))
            # Ruido leve en el embedding para evitar duplicados exactos
            emb_aug = X_emb_tr[idx] + rng.normal(0.0, 0.01, size=X_emb_tr[idx].shape).astype(np.float32)
            embs.append(normalizar_l2(emb_aug))
            imgs.append(aumentar_imagen(X_img_tr[idx], rng))
            ys.append(clase_id)

    X_emb_bal = np.array(embs, dtype=np.float32)
    X_img_bal = np.array(imgs, dtype=np.uint8)
    y_bal = np.array(ys, dtype=np.int64)
    orden = rng.permutation(len(y_bal))
    return X_emb_bal[orden], X_img_bal[orden], y_bal[orden]


def main() -> None:
    if not YUNET_PATH.exists() or not SFACE_PATH.exists():
        raise FileNotFoundError("Faltan los modelos preentrenados en models/pretrained/ (YuNet y SFace).")

    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.7, 0.3, 5000)
    reconocedor = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")

    embeddings = []
    imagenes = []
    etiquetas = []

    print("Detectando y alineando rostros con YuNet + extrayendo rasgos con SFace...")
    for clase_id, nombre in enumerate(CLASES):
        carpeta = CARPETA_RAW / nombre
        rutas = sorted(p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)
        ok_count = 0
        for i, ruta in enumerate(rutas, 1):
            img = cv2.imread(str(ruta))
            if img is None:
                continue
            res = procesar_imagen(img, detector, reconocedor)
            if res is not None:
                emb, gris_64 = res
                embeddings.append(emb)
                imagenes.append(gris_64)
                etiquetas.append(clase_id)
                ok_count += 1
            if i % 500 == 0:
                print(f"    {nombre}: {i}/{len(rutas)} procesadas ({ok_count} rostros válidos)...")
        print(f"  [{clase_id}] {nombre:<20}: {ok_count}/{len(rutas)} rostros válidos")

    X_emb = np.array(embeddings, dtype=np.float32)
    X_img = np.array(imagenes, dtype=np.uint8)
    y = np.array(etiquetas, dtype=np.int64)

    # Mismo split estratificado 70% Train / 15% Val / 15% Test para embeddings e imágenes
    indices = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, stratify=y, random_state=SEMILLA
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEMILLA
    )

    print("\nDistribución ANTES de Data Augmentation:")
    for nombre_split, ys in [("Train (70%)", y_train), ("Val   (15%)", y_val), ("Test  (15%)", y_test)]:
        conteos = [int(np.sum(ys == i)) for i in range(len(CLASES))]
        print(f"  {nombre_split}: total={len(ys):5d} -> por clase {conteos}")

    X_emb_tr, X_img_tr, y_tr_bal = balancear_train(X_emb[idx_train], X_img[idx_train], y_train)
    conteos_aug = [int(np.sum(y_tr_bal == i)) for i in range(len(CLASES))]
    print(f"Train DESPUÉS de Data Augmentation: total={len(y_tr_bal)} -> por clase {conteos_aug}")

    SALIDA_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SALIDA_NPZ,
        # Embeddings preentrenados SFace (128 valores) -> KNN, Árbol, RF, SVM
        X_emb_train=X_emb_tr,
        X_emb_val=X_emb[idx_val],
        X_emb_test=X_emb[idx_test],
        # Imágenes alineadas 64x64 [0, 1] -> CNN propia
        X_train=X_img_tr.astype(np.float32) / 255.0,
        X_val=X_img[idx_val].astype(np.float32) / 255.0,
        X_test=X_img[idx_test].astype(np.float32) / 255.0,
        y_train=y_tr_bal,
        y_val=y_val,
        y_test=y_test,
        clases=np.array(CLASES),
    )
    print(f"\nDataset preprocesado (YuNet + SFace + 64x64) guardado en: {SALIDA_NPZ}")


if __name__ == "__main__":
    main()
