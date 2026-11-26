# Reconocimiento Facial con IA y Señalización LED (ESP32)

Sistema de detección y reconocimiento facial en tiempo real que clasifica **5 categorías** (4 personas autorizadas + no autorizados) y compara **5 algoritmos de IA entrenados desde cero**:

* **Detección y recorte facial:** **YuNet** (`cv2.FaceDetectorYN`, 228 KB) usado **únicamente** para detectar el rostro y recortarlo/alinearlo a `64×64` en escala de grises + `equalizeHist`.
* **Clasificación (100% entrenada desde cero sobre `64×64`):** **SVM** (`PCA 120`), **CNN** (TensorFlow/Keras), **Random Forest**, **KNN** (`PCA 60`) y **Árbol de Decisión**.

## Resultados en Test (15% — 3,420 rostros)

| Modelo | Entrada | Accuracy | F1 Macro | Tiempo `.fit()` |
| :--- | :--- | :---: | :---: | :---: |
| **SVM (`rbf, C=10`)** *(Ganador)* | 64×64 + PCA 120 | **99.65%** | **0.9963** | 26.12 s |
| **CNN (`10` épocas)** | 64×64 (2D) | **99.39%** | **0.9938** | 206.70 s |
| **Random Forest (`200` árboles)** | 64×64 (4096 px) | **98.63%** | **0.9853** | 18.66 s |
| **KNN (`k=1, cosine`)** | 64×64 + PCA 60 | **98.39%** | **0.9822** | **3.96 s** |
| **Árbol de Decisión (`depth=20`)** | 64×64 (4096 px) | **90.29%** | **0.8996** | 75.16 s |

## Clases y Colores (ESP32)

| Clase | Pin ESP32 | Persona / Estado | Color |
| :---: | :---: | :--- | :--- |
| `0` | `GPIO 23` | No Autorizado | Rojo |
| `1` | `GPIO 22` | Gabriel Llerena | Verde |
| `2` | `GPIO 21` | Paul Hurtado | Morado |
| `3` | `GPIO 19` | Erick Aguilar | Azul |
| `4` | `GPIO 18` | Maybelline Navarro | Blanco |

## Cómo clonar y ejecutar el sistema (`05_sistema_led.py`)

Los 5 modelos entrenados y el detector YuNet (`228 KB`) están incluidos en `models/`, así que **solo necesitas clonar, instalar dependencias y ejecutar**:

### 1. Crear entorno virtual e instalar dependencias (Python 3.12)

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

### 2. Ejecutar en tiempo real (`05_sistema_led.py`)

**Prueba rápida con webcam de la laptop (sin ESP32):**
```bash
python src/05_sistema_led.py --fuente 0 --esp32-ip ""
```

**Sistema completo en red del celular (Cámara IP + ESP32 con 5 LEDs por Wi-Fi):**
```bash
python src/05_sistema_led.py \
  --modelo svm \
  --fuente http://<IP_DE_IP_WEBCAM>:8080/video \
  --esp32-ip 10.253.206.69
```

También puedes elegir cualquiera de los otros modelos entrenados (`--modelo cnn`, `rf`, `knn` o `arbol`). Para cerrar la ventana presiona **`q`**, **`ESC`** o el botón **`X`**.

## Pipeline completo (reentrenar desde cero)

1. `python src/01_construir_dataset.py`
2. `python src/02_preprocesar.py`
3. `python src/03_knn.py`, `03_arbol.py`, `03_random_forest.py`, `03_svm.py`, `03_cnn.py`
4. `python src/04_comparar_metricas.py`
5. `python src/05_sistema_led.py`

## Firmware ESP32

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/led_esp32
arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 firmware/led_esp32
```

## Documentación

* [docs/01_resumen_y_clases.md](docs/01_resumen_y_clases.md)
* [docs/02_arquitectura_y_algoritmos.md](docs/02_arquitectura_y_algoritmos.md)
* [docs/03_dataset_y_pipeline.md](docs/03_dataset_y_pipeline.md)
* [docs/04_hardware_esp32_led.md](docs/04_hardware_esp32_led.md)
