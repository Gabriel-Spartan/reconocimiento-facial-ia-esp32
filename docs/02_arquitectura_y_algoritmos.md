# Arquitectura del Sistema y Algoritmos de IA

## Arquitectura en 4 Capas

El sistema se organiza en cuatro capas desacopladas para facilitar la experimentación comparativa y mantener el código simple y directo:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 1: ADQUISICIÓN Y PREPROCESAMIENTO DE IMÁGENES (OpenCV)             │
│  • Entrada: Videos en videos/, dataset LFW o cámara web en vivo.        │
│  • Detección de rostro (ROI): Haar Cascade (OpenCV).                    │
│    ├── Sin rostro ──► El sistema permanece en espera (Standby).         │
│    └── Con rostro ──► Recorte facial, escala de grises, equalizeHist,   │
│                       tamaño fijo (64x64 px) y píxeles en [0, 1].       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 2: ENTRENAMIENTO COMPARATIVO DE ALGORITMOS (Python)                │
│                                                                         │
│  ┌──────────────────────────────────┐  ┌──────────────────────────────┐ │
│  │ Modelos Clásicos (Scikit-Learn)  │  │ Deep Learning (TF / Keras)   │ │
│  │ Entrada: Vector aplanado 1D      │  │ Entrada: Imagen 2D           │ │
│  │ (4096 píxeles en [0, 1])         │  │ (64x64x1 en [0, 1])          │ │
│  │                                  │  │                              │ │
│  │ 1. K-Nearest Neighbors (KNN)     │  │ 4. Red Neuronal              │ │
│  │ 2. Árbol de Decisión             │  │    Convolucional (CNN)       │ │
│  │ 3. Random Forest                 │  │                              │ │
│  └─────────────────┬────────────────┘  └──────────────┬───────────────┘ │
└────────────────────┼──────────────────────────────────┼─────────────────┘
                     └─────────────────┬────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 3: BENCHMARKING Y SELECCIÓN DEL MODELO GANADOR                     │
│  • Evaluación sobre el conjunto de prueba ciega (15% Test).             │
│  • Métricas medidas:                                                    │
│      1. Accuracy (Exactitud global)                                     │
│      2. F1-Score (macro / weighted para las 5 clases)                   │
│      3. Tiempo de Entrenamiento (segundos en ejecutar .fit())           │
│  • Selección del modelo ganador (.joblib o .keras).                     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 4: INFERENCIA EN TIEMPO REAL Y SEÑALIZACIÓN (Webcam + ESP32 LED)   │
│  • Inferencia en vivo con la webcam de la laptop y el modelo ganador.   │
│  • Confirmación tras N frames consecutivos iguales (evita parpadeos).   │
│  • Muestra en pantalla recuadro, nombre y color correspondiente.        │
│  • Envía comando serial ('0'..'4') al ESP32 si está conectado.          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Algoritmos Comparados

Todos los modelos reciben la **misma imagen facial recortada (`64x64` px, escala de grises, normalizada a `[0, 1]`)** para que la comparación sea justa:

1. **K-Nearest Neighbors (KNN):** Recibe el vector 1D (`4096` valores). Clasifica midiendo la distancia entre los píxeles del rostro entrante y los ejemplos almacenados.
2. **Árbol de Decisión (*Decision Tree*):** Recibe el vector 1D (`4096` valores). Construye reglas jerárquicas de umbral sobre las intensidades de píxeles.
3. **Random Forest:** Recibe el vector 1D (`4096` valores). Combina múltiples árboles de decisión entrenados sobre subconjuntos aleatorios para reducir el sobreajuste.
4. **Red Neuronal Convolucional (CNN — TensorFlow/Keras):** Recibe la imagen 2D (`64x64x1`). Usa 2 bloques `Conv2D + MaxPooling2D`, `Flatten`, `Dense` y salida `Dense(5, activation='softmax')` con `sparse_categorical_crossentropy`.

## Métricas de Evaluación

| Métrica | Qué mide en el proyecto | Nota técnica |
| :--- | :--- | :--- |
| **Accuracy** | Porcentaje total de predicciones correctas entre las 5 clases. | Evalúa el rendimiento global sobre el conjunto Test (15%). |
| **F1-Score** | Balance entre *Precision* y *Recall* en las 5 clases (`macro` / `weighted`). | Evita resultados engañosos si hay ligeras diferencias de cantidad entre clases. |
| **Tiempo de Entrenamiento** | Segundos que tarda `.fit()` medidos con `time.perf_counter()`. | Aplica a los 4 algoritmos: indexación en KNN, construcción de nodos en Árbol/RF y épocas en la CNN. |
