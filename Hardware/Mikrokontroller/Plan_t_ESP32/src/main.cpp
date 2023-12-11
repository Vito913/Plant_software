#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WebServer.h>
#include <map>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include <EEPROM.h>

#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11
#define PASSWORD_SIZE 40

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
  String passwordString = "";
  //terminal setup
  Serial.begin(9600);
  Serial.println("Works");
  
  EEPROM.begin(PASSWORD_SIZE);
  char password[PASSWORD_SIZE];
  for (int i = 0; i < PASSWORD_SIZE; i++) {
    password[i] = EEPROM.read(i);
  }
  password[PASSWORD_SIZE - 1] = '\0';
  if (password[0] == '\0'){

    // Setup webserver to ask for password
    server.on("/", handleRoot);
    server.on("/setPassword", handleSetWifi);
    server.begin();
    while (password[0] == '\0') {
      server.handleClient();
      // save the input from the server onto the eeprom
      if (server.hasArg("SSID") && server.hasArg("password")) {
        for (int i = 0; i < strlen(ssid); i++) {
          EEPROM.write(i, ssid[i]);
        }
        for (int i = 0; i < strlen(password); i++) {
          EEPROM.write(i + strlen(ssid), password[i]);
        }
        EEPROM.commit();
        // reset microcontroller
        ESP.restart();
      }
    }

  } else {
    passwordString = String(password);
    char SSID[] = "";
    for (int i = 0; i < strlen(ssid); i++) {
      SSID[i] = EEPROM.read(i);
    }
    String SSIDString = String(SSID);
    WiFi.begin(SSIDString.c_str(), passwordString.c_str());
  }

  // mositure sensor setup
  dht.begin();
  //wifi setup
  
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

void handleRoot(){
  String html ="<form method ='post' action='/setPassword'>";
  html += "ssid: <input type='text' name='ssid'><br>";
  html += "Password: <input type='password' name='password'><br>";
  html += "</form>";
  server.send(200, "text/html", html);
}
void handleSetWifi(){
  String ssid = server.arg("ssid");
  String password = server.arg("password");
  Serial.println(ssid);
  Serial.println(password);
  server.send(200, "text/plain", "ok");
  // save the ssid and password to the eeprom
  for (int i = 0; i < ssid.length(); i++) {
    EEPROM.write(i, ssid[i]);
  }
  for (int i = 0; i < password.length(); i++) {
    EEPROM.write(i + ssid.length(), password[i]);
  }
  EEPROM.commit();
}