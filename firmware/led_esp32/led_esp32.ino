/*
 * led_esp32.ino
 * Nodo actuador IoT (ESP32 en Power Bank) conectado al Hotspot 2.4 GHz del celular.
 * Levanta un servidor HTTP y controla 5 LEDs externos (con resistencia de 220 Ω c/u):
 *
 *   GET /estado?c=0  -> LED Rojo   (GPIO 25) -> No Autorizado
 *   GET /estado?c=1  -> LED Verde  (GPIO 26) -> Gabriel Llerena
 *   GET /estado?c=2  -> LED Morado (GPIO 27) -> Paul Hurtado
 *   GET /estado?c=3  -> LED Azul   (GPIO 14) -> Erick Aguilar
 *   GET /estado?c=4  -> LED Blanco (GPIO 33) -> Maybelline Navarro
 *   GET /estado?c=X  -> Todos apagados (Sin rostro / Standby)
 */

#include <WiFi.h>
#include <WebServer.h>

// === CONFIGURAR CON EL HOTSPOT 2.4 GHz DE TU CELULAR ===
const char* WIFI_SSID = "TU_HOTSPOT_24GHZ";
const char* WIFI_PASS = "TU_CONTRASENA";

// 5 pines GPIO seguros (no son strapping pins) para los 5 LEDs externos
const int PINES_LED[5] = {
  25, // '0' -> Rojo   (No Autorizado)
  26, // '1' -> Verde  (Gabriel Llerena)
  27, // '2' -> Morado (Paul Hurtado)
  14, // '3' -> Azul   (Erick Aguilar)
  33  // '4' -> Blanco (Maybelline Navarro)
};

WebServer server(80);
char estadoActual = 'X';

void apagarTodos() {
  for (int i = 0; i < 5; i++) {
    digitalWrite(PINES_LED[i], LOW);
  }
}

void aplicarEstado(char c) {
  apagarTodos();
  estadoActual = c;
  if (c >= '0' && c <= '4') {
    digitalWrite(PINES_LED[c - '0'], HIGH);
  }
}

void manejarRaiz() {
  server.send(200, "text/plain", "ESP32 Facial LED OK. Usa /estado?c=0..4 o X");
}

void manejarEstado() {
  if (!server.hasArg("c")) {
    server.send(400, "text/plain", "Falta parametro ?c=0..4 o X");
    return;
  }

  String valor = server.arg("c");
  if (valor.length() == 0) {
    server.send(400, "text/plain", "Parametro c vacio");
    return;
  }

  char c = valor.charAt(0);
  if ((c >= '0' && c <= '4') || c == 'X') {
    aplicarEstado(c);
    Serial.print("Estado recibido -> ");
    Serial.println(c);
    server.send(200, "text/plain", String("OK:") + c);
  } else {
    server.send(400, "text/plain", "Valor invalido. Usa 0..4 o X");
  }
}

void setup() {
  Serial.begin(115200);

  for (int i = 0; i < 5; i++) {
    pinMode(PINES_LED[i], OUTPUT);
    digitalWrite(PINES_LED[i], LOW);
  }

  Serial.print("Conectando a Wi-Fi: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }

  Serial.println("\nWi-Fi conectado!");
  Serial.print("IP del ESP32: http://");
  Serial.println(WiFi.localIP());

  // Barrido rápido de los 5 LEDs al conectarse al Wi-Fi
  for (int i = 0; i < 5; i++) {
    digitalWrite(PINES_LED[i], HIGH);
    delay(150);
    digitalWrite(PINES_LED[i], LOW);
  }

  server.on("/", manejarRaiz);
  server.on("/estado", manejarEstado);
  server.begin();
  Serial.println("Servidor HTTP listo en puerto 80.");
}

void loop() {
  server.handleClient();
}
