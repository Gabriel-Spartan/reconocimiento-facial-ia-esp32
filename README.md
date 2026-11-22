# Reconocimiento Facial con IA y Señalización LED (ESP32)

Sistema de detección y reconocimiento facial en tiempo real que clasifica **5 categorías** (4 personas autorizadas + no autorizados) y compara **5 algoritmos de IA** bajo el mismo preprocesamiento (`64×64` px, escala de grises, Haar Cascade y `equalizeHist`):

* **Random Forest** *(ganador en Test: 91.35% Accuracy, 0.9144 F1 Macro)*
* **SVM** *(91.35% Accuracy, 0.9114 F1 Macro)*
* **CNN** *(TensorFlow/Keras — 88.46% Accuracy)*
* **KNN** *(StandardScaler + PCA(60) + cosine — 83.65% Accuracy)*
* **Árbol de Decisión** *(75.00% Accuracy)*

## Clases y Colores

| Clase | Persona / Estado | Color |
| :---: | :--- | :--- |
| `0` | No Autorizado | Rojo |
| `1` | Gabriel Llerena | Verde |
| `2` | Paul Hurtado | Morado |
| `3` | Erick Aguilar | Azul |
| `4` | Maybelline Navarro | Blanco |

## Cómo clonar y probar la cámara (`prueba_camara.py`)

Los 5 modelos ya entrenados están incluidos en `models/`, así que **solo necesitas clonar, instalar dependencias y ejecutar**:

### 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd <CARPETA_DEL_REPOSITORIO>
```

### 2. Crear entorno virtual e instalar dependencias (Python 3.12)

En **Linux / macOS**:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En **Windows (PowerShell)**:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Ejecutar la prueba en vivo con cámara web

Con el modelo ganador (**Random Forest**):
```bash
python src/prueba_camara.py
```

También puedes probar cualquiera de los otros modelos entrenados:
```bash
python src/prueba_camara.py --modelo svm
python src/prueba_camara.py --modelo cnn
python src/prueba_camara.py --modelo knn
python src/prueba_camara.py --modelo arbol
```

Para cerrar la ventana presiona **`q`**, **`ESC`** o el botón **`X`**.

## Reentrenar desde cero (opcional)

Los videos y fotos crudas (`videos/` y `data/`) se mantienen privados fuera del repositorio. Si dispones de los videos en `videos/`, el orden de ejecución es:

1. `python videos/extraer_frames.py <video.mp4> --cada 0.5`
2. `python src/01_construir_dataset.py`
3. `python src/02_preprocesar.py`
4. `python src/03_knn.py`, `03_arbol.py`, `03_random_forest.py`, `03_svm.py`, `03_cnn.py`
5. `python src/04_comparar_metricas.py`

## Documentación

* [docs/01_resumen_y_clases.md](docs/01_resumen_y_clases.md)
* [docs/02_arquitectura_y_algoritmos.md](docs/02_arquitectura_y_algoritmos.md)
* [docs/03_dataset_y_pipeline.md](docs/03_dataset_y_pipeline.md)
* [docs/04_hardware_esp32_led.md](docs/04_hardware_esp32_led.md)
