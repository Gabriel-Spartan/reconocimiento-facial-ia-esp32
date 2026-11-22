# Hardware: ESP32 y Señalización LED RGB

## Componentes Mínimos

* **Laptop con cámara web (Fedora):** ejecuta OpenCV y el modelo ganador de IA.
* **ESP32 CP2102 (38 pines, 4 MB):** conectado por USB (`/dev/ttyUSB0`).
* **1 LED RGB** (4 patas) + **3 resistencias de 220 Ω**.

> **Pendiente de confirmar antes de cargar el firmware:** tipo físico del LED RGB (cátodo común o ánodo común) y comportamiento cuando no hay rostro frente a la cámara (apagado `'X'` o mantener último color).

## Conexión Propuesta (ESP32)

| Pin ESP32 | Canal LED RGB | Resistencia |
| :--- | :--- | :--- |
| `GPIO 25` | Rojo (R) | 220 Ω |
| `GPIO 26` | Verde (G) | 220 Ω |
| `GPIO 27` | Azul (B) | 220 Ω |
| `GND` *(si es cátodo común)* | Común | — |

## Protocolo Serial (`115200` baud)

El script `src/05_sistema_led.py` envía un solo carácter ASCII por USB **únicamente cuando cambia el estado confirmado** (tras `N` frames consecutivos iguales):

| Carácter | Clase | Persona / Estado | Color LED (R, G, B) |
| :---: | :--- | :--- | :--- |
| `'0'` | `no_autorizado` | Acceso denegado | **Rojo** `(255, 0, 0)` |
| `'1'` | `gabriel_llerena` | Gabriel Llerena | **Verde** `(0, 255, 0)` |
| `'2'` | `paul_hurtado` | Paul Hurtado | **Morado** `(180, 0, 255)` |
| `'3'` | `erick_aguilar` | Erick Aguilar | **Azul** `(0, 0, 255)` |
| `'4'` | `maybelline_navarro` | Maybelline Navarro | **Blanco** `(255, 255, 255)` |
| `'X'` *(opcional)* | Sin rostro | En espera (Standby) | **Apagado** `(0, 0, 0)` |

## Modo de Prueba sin ESP32 Conectado

`src/05_sistema_led.py` funcionará normalmente aunque el ESP32 no esté conectado por USB: si no detecta el puerto serial, mostrará un aviso en consola y continuará operando con la cámara web y la señalización visual en pantalla (recuadro, nombre y color).
