"""
03_arbol.py

Entrena y evalúa el modelo Árbol de Decisión (DecisionTreeClassifier):
- Selecciona la mejor profundidad (max_depth) en Validación (15%).
- Mide el tiempo de entrenamiento (.fit()) con time.perf_counter().
- Evalúa Accuracy y F1-Score en Test (15%).
- Guarda el modelo en models/arbol_rostro.joblib y sus métricas en models/resultados.json.
"""

import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.tree import DecisionTreeClassifier

RAIZ = Path(__file__).resolve().parent.parent
DATASET_NPZ = RAIZ / "data" / "processed" / "dataset.npz"
MODELO_PATH = RAIZ / "models" / "arbol_rostro.joblib"
RESULTADOS_JSON = RAIZ / "models" / "resultados.json"
SEMILLA = 42


def guardar_resultado(nombre: str, datos: dict) -> None:
    resultados = {}
    if RESULTADOS_JSON.exists():
        resultados = json.loads(RESULTADOS_JSON.read_text(encoding="utf-8"))
    resultados[nombre] = datos
    RESULTADOS_JSON.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    data = np.load(DATASET_NPZ, allow_pickle=True)
    clases = list(data["clases"])

    X_train = data["X_train"].reshape(len(data["X_train"]), -1)
    y_train = data["y_train"]
    X_val = data["X_val"].reshape(len(data["X_val"]), -1)
    y_val = data["y_val"]
    X_test = data["X_test"].reshape(len(data["X_test"]), -1)
    y_test = data["y_test"]

    # Buscar mejor max_depth en Validación
    mejor_depth = None
    mejor_val_acc = -1.0
    print("Buscando mejor max_depth en Validación:")
    for depth in [5, 10, 15, 20, None]:
        arbol_tmp = DecisionTreeClassifier(max_depth=depth, random_state=SEMILLA)
        arbol_tmp.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, arbol_tmp.predict(X_val))
        print(f"  max_depth={str(depth):<4} -> Val Accuracy: {val_acc:.4f}")
        if val_acc > mejor_val_acc:
            mejor_val_acc = val_acc
            mejor_depth = depth

    # Entrenar modelo final midiendo tiempo de .fit()
    modelo = DecisionTreeClassifier(max_depth=mejor_depth, random_state=SEMILLA)
    inicio = time.perf_counter()
    modelo.fit(X_train, y_train)
    tiempo_entrenamiento = time.perf_counter() - inicio

    # Evaluación en Test (15%)
    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print(f"\n=== Resultados Árbol de Decisión (max_depth={mejor_depth}) en Test ===")
    print(f"Accuracy:               {acc:.4f}")
    print(f"F1-Score (macro):       {f1_macro:.4f}")
    print(f"F1-Score (weighted):    {f1_weighted:.4f}")
    print(f"Tiempo entrenamiento:   {tiempo_entrenamiento:.4f} s\n")
    print(classification_report(y_test, y_pred, target_names=clases, digits=4))

    MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, MODELO_PATH)
    guardar_resultado(
        "Arbol_Decision",
        {
            "max_depth": mejor_depth,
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
