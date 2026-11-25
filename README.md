# Reconocimiento Facial con IA y Señalización LED (ESP32)

Sistema de detección y reconocimiento facial en tiempo real que clasifica **5 categorías** (4 personas autorizadas + no autorizados) combinando:

* **Detección y alineación facial:** **YuNet** (`cv2.FaceDetectorYN`, OpenCV) con soporte para múltiples rostros, inclinaciones y perfiles.
* **Extracción de características:**
  * **SFace (`128` embeddings preentrenados):** entrada para **SVM, Random Forest, KNN y Árbol de Decisión**.
  * **Imagen alineada `64×64` en escala de grises:** entrada para que la **CNN propia (TensorFlow/Keras)** extraiga sus propias características.

## Resultados en Test (15%)

| Modelo | Entrada | Accuracy | F1 Macro | Tiempo `.fit()` |
| :--- | :--- | :---: | :---: | :---: |
| **SVM (`rbf, C=10`)** *(Ganador)* | SFace 128D | **99.94%** | **0.9993** | 7.40 s |
| **CNN (`17` épocas)** | 64×64 alineado | **99.50%** | **0.9943** | 439.90 s |
| **Random Forest (`200` árboles)** | SFace 128D | **99.09%** | **0.9911** | 3.69 s |
| **KNN (`k=1, cosine`)** | SFace 128D | **97.72%** | **0.9761** | **0.002 s** |
| **Árbol de Decisión** | SFace 128D | **94.36%** | **0.9421** | 2.95 s |

## Clases y Colores

| Clase | Persona / Estado | Color |
| :---: | :--- | :--- |
| `0` | No Autorizado | Rojo |
| `1` | Gabriel Llerena | Verde |
| `2` | Paul Hurtado | Morado |
| `3` | Erick Aguilar | Azul |
| `4` | Maybelline Navarro | Blanco |

## Cómo clonar y ejecutar el sistema (`05_sistema_led.py`)

Los modelos entrenados y los `.onnx` preentrenados (`YuNet` y `SFace`) están incluidos en `models/`, así que **solo necesitas clonar, instalar dependencias y ejecutar** (funciona también sin ESP32 conectado):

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
python src/05_sistema_led.py
```

**Sistema completo en red del celular (Cámara IP + ESP32 con 5 LEDs por Wi-Fi):**
```bash
python src/05_sistema_led.py \
  --modelo svm \
  --fuente http://192.168.43.1:8080/video \
  --esp32-ip 192.168.43.120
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
