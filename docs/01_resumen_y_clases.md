# Resumen del Proyecto y Clases

## Objetivo

Construir un sistema simple y directo de reconocimiento facial en tiempo real que:

1. **Detecte** rostros humanos frente a la cámara web de la laptop (Fedora).
2. **Clasifique** el rostro detectado en **5 categorías** (4 personas autorizadas + 1 clase de no autorizados).
3. **Compare 4 algoritmos de IA** bajo el mismo preprocesamiento (**KNN, Árbol de Decisión, Random Forest y CNN en TensorFlow/Keras**) usando **Accuracy, F1-Score y Tiempo de Entrenamiento**.
4. **Señalice el resultado** en pantalla y encienda el color correspondiente en un **LED RGB** controlado por un **ESP32** mediante comunicación serial USB (con soporte para pruebas rápidas solo con la cámara, sin ESP32 conectado).

## Clases, Personas y Colores

| Clase | Carpeta / ID | Persona / Estado | Comando Serial | Color LED (R, G, B) |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `no_autorizado` | No autorizado (acceso denegado) | `'0'` | **Rojo** `(255, 0, 0)` |
| `1` | `gabriel_llerena` | Gabriel Llerena | `'1'` | **Verde** `(0, 255, 0)` |
| `2` | `paul_hurtado` | Paul Hurtado | `'2'` | **Morado** `(180, 0, 255)` |
| `3` | `erick_aguilar` | Erick Aguilar | `'3'` | **Azul** `(0, 0, 255)` |
| `4` | `maybelline_navarro` | Maybelline Navarro | `'4'` | **Blanco** `(255, 255, 255)` |
| — | *(sin rostro)* | En espera (Standby) | `'X'` *(por confirmar)* | **Apagado** `(0, 0, 0)` |

## Documentación del Sistema

* [01_resumen_y_clases.md](01_resumen_y_clases.md): Objetivo general, personas autorizadas y asignación de colores.
* [02_arquitectura_y_algoritmos.md](02_arquitectura_y_algoritmos.md): Arquitectura en 4 capas, los 4 algoritmos de IA y métricas de comparación.
* [03_dataset_y_pipeline.md](03_dataset_y_pipeline.md): Videos, extracción de frames, preprocesamiento, estructura del repositorio y flujo paso a paso.
* [04_hardware_esp32_led.md](04_hardware_esp32_led.md): Conexión del ESP32 con el LED RGB, protocolo serial y modo de prueba sin hardware.
