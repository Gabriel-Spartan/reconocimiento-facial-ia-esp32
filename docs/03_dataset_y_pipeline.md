# Dataset, Preprocesamiento y Pipeline de Ejecución

## Composición del Dataset

* **Clase `0` (`no_autorizado`):** 150–200 imágenes descargadas del dataset público **LFW (*Labeled Faces in the Wild*)** mediante `scikit-learn` (`fetch_lfw_people` sin recorte cerrado previo). Opcionalmente se puede complementar con frames de otras personas grabadas con la misma cámara.
* **Clases `1` a `4` (`gabriel_llerena`, `paul_hurtado`, `erick_aguilar`, `maybelline_navarro`):** 60–80 frames espaciados por persona, extraídos automáticamente desde los videos colocados en `videos/`.
  * Cada video contiene a **una sola persona** (con fondo blanco) y su nombre está indicado en el nombre del archivo.
  * Los frames se extraen con separación temporal (ej. ~0.4–0.5 s) para evitar fotogramas casi idénticos.

> **Regla de integridad y homogeneidad:** La partición estratificada (**70% Train / 15% Val / 15% Test**) se realiza **antes** de aplicar *Data Augmentation* para que Val y Test contengan únicamente imágenes reales nunca vistas. Todas las clases pasan exactamente por el mismo detector y preprocesamiento.

## Estructura del Proyecto

```text
proyecto/
├── docs/
│   ├── 01_resumen_y_clases.md
│   ├── 02_arquitectura_y_algoritmos.md
│   ├── 03_dataset_y_pipeline.md
│   └── 04_hardware_esp32_led.md
├── videos/                          # Videos fuente (1 persona por video, nombre en el archivo)
├── data/
│   ├── raw/
│   │   ├── no_autorizado/           # Imágenes LFW (150–200)
│   │   ├── gabriel_llerena/         # Frames extraídos (Verde)
│   │   ├── paul_hurtado/            # Frames extraídos (Morado)
│   │   ├── erick_aguilar/           # Frames extraídos (Azul)
│   │   └── maybelline_navarro/      # Frames extraídos (Blanco)
│   └── processed/                   # Conjuntos train/val/test preprocesados (64x64)
├── src/
│   ├── 01_construir_dataset.py      # Extrae frames de videos/ + descarga LFW
│   ├── 02_preprocesar.py            # Haar Cascade, 64x64 gris, equalizeHist, split 70/15/15 y augmentation
│   ├── 03_entrenar_modelos.py       # Entrena KNN, Árbol, Random Forest (.joblib) y CNN (.keras)
│   ├── 04_comparar_metricas.py      # Evalúa en Test (15%): Accuracy, F1-Score, Tiempo y gráficas
│   └── 05_sistema_led.py            # Webcam + modelo ganador + serial opcional al ESP32
├── models/                          # Modelos entrenados listos para inferencia
├── firmware/
│   └── led_esp32.ino                # Código ESP32 para recibir '0'..'4' y encender el LED RGB
└── requirements.txt
```

## Flujo Paso a Paso

### Paso 0: Entorno virtual y dependencias
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Dependencias (`requirements.txt`): `opencv-python`, `numpy`, `scikit-learn`, `tensorflow`, `joblib`, `matplotlib`, `pyserial`.

### Paso 1: Construcción del dataset (`src/01_construir_dataset.py`)
* Lee los videos de `videos/`, identifica a la persona según el nombre del archivo y extrae frames espaciados donde se detecte rostro.
* Descarga 150–200 imágenes de LFW en `data/raw/no_autorizado/`.

### Paso 2: Preprocesamiento y partición (`src/02_preprocesar.py`)
* Aplica el mismo pipeline a todas las imágenes:
  1. Detección facial con **Haar Cascade** de OpenCV.
  2. Conversión a escala de grises, recorte y redimensionado a **`64x64` px**.
  3. Ecualización de histograma (`cv2.equalizeHist`) y normalización a `[0, 1]`.
* Divide de forma estratificada en **70% Train / 15% Val / 15% Test**.
* Aplica *Data Augmentation* básico (volteo horizontal, leves rotaciones y ajustes de brillo) **únicamente sobre Train** para equilibrar las 5 clases.

### Paso 3: Entrenamiento (`src/03_entrenar_modelos.py`)
* Entrena KNN, Árbol de Decisión y Random Forest (`models/*.joblib`) con entrada 1D (`4096`).
* Entrena la CNN en TensorFlow/Keras (`models/cnn_rostro.keras`) con entrada 2D (`64x64x1`).
* Guarda los tiempos de entrenamiento (`.fit()`) de cada modelo.

### Paso 4: Comparación de métricas (`src/04_comparar_metricas.py`)
* Evalúa los 4 modelos en el conjunto **Test (15%)**.
* Muestra tabla y gráficas comparativas de **Accuracy**, **F1-Score** y **Tiempo de Entrenamiento** para elegir el ganador.

### Paso 5: Inferencia en tiempo real (`src/05_sistema_led.py`)
* Abre la cámara web de la laptop, aplica el mismo preprocesamiento y predice con el modelo ganador.
* Confirma la identidad tras `N` frames consecutivos iguales (ej. 5–10 frames) y envía el comando serial al ESP32 solo cuando cambia el estado.
