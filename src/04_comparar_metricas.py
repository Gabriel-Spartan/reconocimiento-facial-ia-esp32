"""
04_comparar_metricas.py

Lee models/resultados.json, imprime la tabla comparativa ordenada por
Accuracy y F1-Score (macro), identifica el modelo ganador y genera una
gráfica comparativa en models/comparacion_modelos.png.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RESULTADOS_JSON = RAIZ / "models" / "resultados.json"
GRAFICA_PATH = RAIZ / "models" / "comparacion_modelos.png"


def main() -> None:
    """Imprime la tabla ordenada de los 5 modelos y genera la gráfica comparativa en PNG."""
    if not RESULTADOS_JSON.exists():
        raise FileNotFoundError(f"No se encontró {RESULTADOS_JSON}. Entrena los modelos primero.")

    resultados = json.loads(RESULTADOS_JSON.read_text(encoding="utf-8"))

    # Ordenar de mejor a menor: Accuracy, luego F1 macro, luego menor tiempo
    ordenados = sorted(
        resultados.items(),
        key=lambda item: (-item[1]["accuracy"], -item[1]["f1_macro"], item[1]["tiempo_entrenamiento_s"]),
    )

    print("=== Comparación de Modelos en Test (15%) ===\n")
    print(f"{'Modelo':<16} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12} {'Tiempo (s)':>12}")
    print("-" * 64)
    for nombre, m in ordenados:
        print(
            f"{nombre:<16} {m['accuracy']:>10.4f} {m['f1_macro']:>10.4f} "
            f"{m['f1_weighted']:>12.4f} {m['tiempo_entrenamiento_s']:>12.4f}"
        )

    ganador_nombre, ganador_datos = ordenados[0]
    print(
        f"\nModelo ganador: {ganador_nombre} "
        f"(Accuracy={ganador_datos['accuracy']:.4f}, F1={ganador_datos['f1_macro']:.4f}, "
        f"Tiempo={ganador_datos['tiempo_entrenamiento_s']:.4f}s)"
    )
    print(f"Archivo del modelo ganador: {ganador_datos['archivo_modelo']}")

    # Gráficas comparativas
    nombres = [n.replace("_", "\n") for n, _ in ordenados]
    accuracies = [m["accuracy"] * 100 for _, m in ordenados]
    f1_macros = [m["f1_macro"] * 100 for _, m in ordenados]
    tiempos = [m["tiempo_entrenamiento_s"] for _, m in ordenados]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Subgráfica 1: Accuracy y F1-Score
    x = np.arange(len(nombres))
    ancho = 0.36
    b1 = ax1.bar(x - ancho / 2, accuracies, ancho, label="Accuracy (%)", color="#2563eb")
    b2 = ax1.bar(x + ancho / 2, f1_macros, ancho, label="F1-Score Macro (%)", color="#16a34a")
    ax1.set_title("Desempeño en Test (15%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(nombres)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Porcentaje (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()
    for barra in list(b1) + list(b2):
        h = barra.get_height()
        ax1.text(barra.get_x() + barra.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Subgráfica 2: Tiempo de entrenamiento
    b3 = ax2.bar(x, tiempos, width=0.5, color="#f59e0b")
    ax2.set_title("Tiempo de Entrenamiento (.fit())")
    ax2.set_xticks(x)
    ax2.set_xticklabels(nombres)
    ax2.set_ylabel("Segundos (s)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for barra in b3:
        h = barra.get_height()
        ax2.text(barra.get_x() + barra.get_width() / 2, h + max(tiempos) * 0.02, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Comparación de Algoritmos de Reconocimiento Facial (5 Clases)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAFICA_PATH, dpi=150)
    plt.close(fig)
    print(f"Gráfica guardada en: {GRAFICA_PATH}")


if __name__ == "__main__":
    main()
