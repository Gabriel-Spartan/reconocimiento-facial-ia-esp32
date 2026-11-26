"""
03_knn.py

Entrena y evalúa K-Nearest Neighbors (KNN) sobre los rostros recortados 64x64
con StandardScaler + PCA(60) propios (ajustados solo en Train) y distancia coseno.
"""

import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
DATASET_NPZ = RAIZ / "data" / "processed" / "dataset.npz"
MODELO_PATH = RAIZ / "models" / "knn_rostro.joblib"
RESULTADOS_JSON = RAIZ / "models" / "resultados.json"
PCA_COMPONENTES = 60
SEMILLA = 42


def guardar_resultado(nombre: str, datos: dict) -> None:
    """Guarda o actualiza las métricas del modelo en models/resultados.json."""
    resultados = {}
    if RESULTADOS_JSON.exists():
        resultados = json.loads(RESULTADOS_JSON.read_text(encoding="utf-8"))
    resultados[nombre] = datos
    RESULTADOS_JSON.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Busca el mejor K en Validación, entrena KNN con PCA(60) y evalúa en Test."""
    data = np.load(DATASET_NPZ, allow_pickle=True)
    clases = list(data["clases"])

    X_train = data["X_train"].reshape(len(data["X_train"]), -1)
    y_train = data["y_train"]
    X_val = data["X_val"].reshape(len(data["X_val"]), -1)
    y_val = data["y_val"]
    X_test = data["X_test"].reshape(len(data["X_test"]), -1)
    y_test = data["y_test"]

    # Ajustar Scaler + PCA una vez para buscar el mejor K rápido en Validación
    prep = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=PCA_COMPONENTES, random_state=SEMILLA))])
    X_tr_pca = prep.fit_transform(X_train)
    X_va_pca = prep.transform(X_val)

    mejor_k = 1
    mejor_val_acc = -1.0
    print(f"Buscando mejor K en Validación (64x64 -> PCA={PCA_COMPONENTES}, cosine):")
    for k in [1, 3, 5, 7, 9]:
        knn_tmp = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine")
        knn_tmp.fit(X_tr_pca, y_train)
        val_acc = accuracy_score(y_val, knn_tmp.predict(X_va_pca))
        print(f"  k={k} -> Val Accuracy: {val_acc:.4f}")
        if val_acc > mejor_val_acc:
            mejor_val_acc = val_acc
            mejor_k = k

    modelo = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=PCA_COMPONENTES, random_state=SEMILLA)),
            ("knn", KNeighborsClassifier(n_neighbors=mejor_k, weights="distance", metric="cosine")),
        ]
    )
    inicio = time.perf_counter()
    modelo.fit(X_train, y_train)
    tiempo_entrenamiento = time.perf_counter() - inicio

    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"\n=== Resultados KNN (64x64, PCA={PCA_COMPONENTES}, cosine, k={mejor_k}) en Test ===")
    print(f"Accuracy:               {acc:.4f}")
    print(f"F1-Score (macro):       {f1_macro:.4f}")
    print(f"F1-Score (weighted):    {f1_weighted:.4f}")
    print(f"Tiempo entrenamiento:   {tiempo_entrenamiento:.4f} s\n")
    print(classification_report(y_test, y_pred, target_names=clases, digits=4))

    MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, MODELO_PATH)
    guardar_resultado(
        "KNN",
        {
            "entrada": "64x64_PCA60",
            "k": mejor_k,
            "metric": "cosine",
            "accuracy": round(float(acc), 4),
            "f1_macro": round(float(f1_macro), 4),
            "f1_weighted": round(float(f1_weighted), 4),
            "tiempo_entrenamiento_s": round(float(tiempo_entrenamiento), 6),
            "archivo_modelo": str(MODELO_PATH.relative_to(RAIZ)),
        },
    )
    print(f"Modelo guardado en: {MODELO_PATH}")


if __name__ == "__main__":
    main()
