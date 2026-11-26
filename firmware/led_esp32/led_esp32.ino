/*
 * led_esp32.ino
 * Nodo actuador IoT (ESP32) conectado al Hotspot 2.4 GHz del celular.
 * Servidor HTTP en puerto 80 para los 5 LEDs externos del protoboard:
 *
 *   GET /estado?c=0  -> LED Rojo   (GPIO 23) -> No Autorizado
 *   GET /estado?c=1  -> LED Verde claro  (GPIO 22) -> Gabriel Llerena
 *   GET /estado?c=2  -> LED Amarillo (GPIO 21) -> Paul Hurtado
 *   GET /estado?c=3  -> LED Azul (GPIO 19) -> Erick Aguilar
 *   GET /estado?c=4  -> LED Verde oscuro (GPIO 18) -> Maybelline Navarro
 *   GET /estado?c=X  -> Todos apagados (Sin rostro / Standby)
 */

#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID = "HonorX6b";
const char* WIFI_PASS = "Admin*12345";

const int PINES_LED[5] = {23, 22, 21, 19, 18};
WebServer server(80);

void apagarTodos() {
  for (int i = 0; i < 5; i++) {
    digitalWrite(PINES_LED[i], LOW);
  }
}

void manejarEstado() {
  if (!server.hasArg("c") || server.arg("c").length() == 0) {
    server.send(400, "text/plain", "Falta ?c=0..4 o X");
    return;
  }

  char c = server.arg("c").charAt(0);
  if ((c >= '0' && c <= '4') || c == 'X') {
    apagarTodos();
    if (c >= '0' && c <= '4') {
      digitalWrite(PINES_LED[c - '0'], HIGH);
    }
    server.send(200, "text/plain", String("OK:") + c);
  } else {
    server.send(400, "text/plain", "Valor invalido");
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 5; i++) {
    pinMode(PINES_LED[i], OUTPUT);
    digitalWrite(PINES_LED[i], LOW);
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }

  Serial.print("\nIP ESP32: ");
  Serial.println(WiFi.localIP());

  // Barrido rápido de los 5 LEDs al conectarse al Wi-Fi
  for (int i = 0; i < 5; i++) {
    digitalWrite(PINES_LED[i], HIGH);
    delay(150);
    digitalWrite(PINES_LED[i], LOW);
  }

  server.on("/estado", manejarEstado);
  server.begin();
}

void loop() {
  server.handleClient();
}