# Hardware y Red Local: Celular + Laptop Fedora + ESP32 (5 LEDs)

## Arquitectura de los 3 Dispositivos (Red del Celular)

1. **Celular (Router Wi-Fi 2.4 GHz + Cámara IP):**
   * Activa la **Zona Wi-Fi (Hotspot)** en banda **2.4 GHz** *(el ESP32 solo detecta redes 2.4 GHz)*.
   * Ejecuta una app de cámara IP (ej. *IP Webcam* o *DroidCam*) que expone el stream local, por ejemplo: `http://192.168.43.1:8080/video`.
2. **Laptop Fedora (Nodo de Procesamiento IA):**
   * Se conecta al Hotspot del celular.
   * Ejecuta `src/05_sistema_led.py` leyendo el video desde la URL de la cámara IP (o desde la webcam local `0`) y enviando peticiones HTTP al ESP32 cuando cambia el estado confirmado.
3. **ESP32 en Power Bank (Nodo Actuador IoT):**
   * Se conecta automáticamente al Hotspot del celular al encenderse y levanta un servidor HTTP en el puerto `80` (ej. `http://192.168.43.120`).
   * Recibe `GET /estado?c=0..4` (o `X`) y enciende el LED externo correspondiente.

## Conexión de los 5 LEDs Externos (ESP32 CP2102 38 pines)

Cada LED se conecta con una **resistencia de 220 Ω** en serie entre su pin GPIO y `GND`:

| Parámetro `c` | Pin ESP32 | Clase | Persona / Estado | Color LED |
| :---: | :---: | :--- | :--- | :--- |
| `'0'` | `GPIO 25` | `no_autorizado` | Acceso denegado | **Rojo** |
| `'1'` | `GPIO 26` | `gabriel_llerena` | Gabriel Llerena | **Verde** |
| `'2'` | `GPIO 27` | `paul_hurtado` | Paul Hurtado | **Morado** |
| `'3'` | `GPIO 14` | `erick_aguilar` | Erick Aguilar | **Azul** |
| `'4'` | `GPIO 33` | `maybelline_navarro` | Maybelline Navarro | **Blanco** |
| `'X'` | — | *(sin rostro)* | En espera (Standby) | **Todos apagados** |

## Compilar y Subir el Firmware

Antes de subir, edita `WIFI_SSID` y `WIFI_PASS` en `firmware/led_esp32/led_esp32.ino` con los datos del Hotspot 2.4 GHz de tu celular:

```bash
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/led_esp32
arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 firmware/led_esp32
```

## Ejecutar el Sistema Completo

```bash
.venv/bin/python src/05_sistema_led.py \
  --modelo svm \
  --fuente http://192.168.43.1:8080/video \
  --esp32-ip 192.168.43.120
```

*(Si omites `--fuente` usa la webcam local `0`; si omites `--esp32-ip` corre solo con pantalla sin enviar HTTP).*
