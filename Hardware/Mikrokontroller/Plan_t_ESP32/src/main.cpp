#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WebServer.h>
#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11

DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

int tempPin = 35;
int lightPin = 33;

const char* ssid = "Zakkies";
const char* password = "Zakkies29";
WebServer server(80);

void setup(){
  Serial.begin(9600);
  Serial.println("Works");
  dht.begin();
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.println("Connecting to WiFi..");
  }
  Serial.println("Connected to the WiFi network");
  Serial.println(WiFi.localIP());
  pinMode(lightPin, INPUT);
  pinMode(tempPin, INPUT);

server.on("/", HTTP_GET, [](){
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();
  int light = analogRead(lightPin);

  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Failed to read from DHT sensor!");
    return;
  }

  String html = "<html><body>";
  html += "<h1>ESP32 Weather Station</h1>";
  html += "<p>Temperature: " + String(temperature) + "</p>";
  html += "<p>Humidity: " + String(humidity) + "</p>";
  html += "<p>Light: " + String(light) + "</p>";
  html += "</body></html>";
});

}

void loop(){
  delay(2000);
  // print out the values of the sensors
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();
  int light = analogRead(lightPin);

  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Failed to read from DHT sensor!");
    return;
  }
  
  Serial.print("Humidity: ");
  Serial.print(humidity);
  Serial.print(" %\t Temperature: ");
  Serial.print(temperature);
  
  if (light < 10) {
    Serial.println(" - Dark");
  } else if (light < 200) {
    Serial.println(" - Dim");
  } else if (light < 500) {
    Serial.println(" - Light");
  } else if (light < 800) {
    Serial.println(" - Bright");
  } else {
    Serial.println(" - Very bright");
  }
}

