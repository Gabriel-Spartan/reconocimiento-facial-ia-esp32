# Reconocimiento Facial con IA y Señalización LED (ESP32)

Sistema de detección y reconocimiento facial en tiempo real que clasifica **5 categorías** (4 personas autorizadas + no autorizados) y compara **5 algoritmos de IA** bajo el mismo preprocesamiento (`64×64` px, escala de grises, Haar Cascade y `equalizeHist`):

* **KNN** (`StandardScaler + PCA(60) + cosine`)
* **Árbol de Decisión**
* **Random Forest** *(ganador en Test: 91.35% Accuracy, 0.9144 F1 Macro)*
* **SVM** *(91.35% Accuracy, 0.9114 F1 Macro)*
* **CNN** *(TensorFlow/Keras)*

## Clases y Colores

| Clase | Persona / Estado | Color |
| :---: | :--- | :--- |
| `0` | No Autorizado | Rojo |
| `1` | Gabriel Llerena | Verde |
| `2` | Paul Hurtado | Morado |
| `3` | Erick Aguilar | Azul |
| `4` | Maybelline Navarro | Blanco |

## Cómo ejecutar la prueba con cámara (`prueba_camara.py`)

### 1. Crear el entorno virtual e instalar dependencias (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Colocar el modelo entrenado en `models/`

Los videos, imágenes del dataset y archivos de modelos entrenados (`.joblib` / `.keras`) **no se suben al repositorio** por privacidad y tamaño.

* **Opción rápida (para probar directo):** copia en la carpeta `models/` el archivo del modelo compartido (por ejemplo `random_forest_rostro.joblib`, `svm_rostro.joblib` o `cnn_rostro.keras`).
* **Opción completa (reentrenar desde cero):** coloca los videos en `videos/` y ejecuta en orden:
  1. `python videos/extraer_frames.py <video.mp4> --cada 0.5`
  2. `python src/01_construir_dataset.py`
  3. `python src/02_preprocesar.py`
  4. `python src/03_random_forest.py` *(o `03_svm.py`, `03_cnn.py`, `03_knn.py`, `03_arbol.py`)*
  5. `python src/04_comparar_metricas.py`

### 3. Ejecutar la cámara en tiempo real

Con el modelo ganador (**Random Forest**):
```bash
.venv/bin/python src/prueba_camara.py
```

Con otro modelo disponible en `models/`:
```bash
.venv/bin/python src/prueba_camara.py --modelo svm
.venv/bin/python src/prueba_camara.py --modelo cnn
```

Para cerrar la ventana presiona **`q`**, **`ESC`** o el botón **`X`**.

## Documentación

* [docs/01_resumen_y_clases.md](docs/01_resumen_y_clases.md)
* [docs/02_arquitectura_y_algoritmos.md](docs/02_arquitectura_y_algoritmos.md)
* [docs/03_dataset_y_pipeline.md](docs/03_dataset_y_pipeline.md)
* [docs/04_hardware_esp32_led.md](docs/04_hardware_esp32_led.md)
