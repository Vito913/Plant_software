#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WebServer.h>
#include <map>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include <esp_efuse.h>
#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11
#define PASSWORD_SIZE 32

DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

int tempPin = 35;
int lightPin = 33;

const char* ssid = "Zakkies";
const char* password = "Zakkies29";
WebServer server(80);

void setup(){
  // Data storage setup

  if (!SPIFFS.begin(true)){
    Serial.println("An Error has occurred while mounting SPIFFS");
    return;
  }
  File file = SPIFFS.open("files/test.txt", FILE_READ);
  if (!file) {
    Serial.println("Failed to open file for reading");
    return;
  }
  file.close();
  
  //terminal setup
  Serial.begin(9600);
  Serial.println("Works");
  
  // //wifi setup password retrieval (secure prolly)
  // uint8_t password[PASSWORD_SIZE];
  // esp_efuse_read_field_blob(3, password, PASSWORD_SIZE * 8)


  //wifi setup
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

  server.begin();
}

void loop(){
  // print out the values of the sensors
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();
  int light = analogRead(lightPin);

  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Failed to read from DHT sensor!");
    return;
  }
  // keep listening for requests
  server.handleClient();
  // if there is a request check which request it is and based on the request do something
  if (server.hasArg("ping")) {
    server.send(200, "text/plain", "pong");
  } else if (server.hasArg("get_sensor_data"))
  {
    informationPing();
  }
}

std::map<std::string, std::string> dataPacketSensorData() {
  std::map<std::string, std::string> sensorData;  
  sensorData["temperature"] = String(dht.readTemperature()).c_str();
  sensorData["humidity"] = String(dht.readHumidity()).c_str();
  sensorData["light"] = String(analogRead(lightPin)).c_str();
  return sensorData;
}

void informationPing(){
  std::map<std::string, std::string> sensorData = dataPacketSensorData();
  // send this data to the server that pinged it
  StaticJsonDocument<200> doc;
  for (const auto& kv : sensorData) {
    doc[kv.first] = kv.second;
  }
  String json;
  serializeJson(doc, json);
  server.send(250, "application/json", json);
}
