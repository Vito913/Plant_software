#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WiFiManager.h>
#include <map>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include <EEPROM.h>
#include <PubSubClient.h>

#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11
#define TEMPERATURE_SENSOR_PIN 35
#define LIGHT_SENSOR_PIN 33


DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

const int SSID_MAX_LENGTH = 40;
const int PASSWORD_MAX_LENGTH = 50;
const int SSID_START_ADDRESS = 0;
const int PASSWORD_START_ADDRESS = SSID_START_ADDRESS + SSID_MAX_LENGTH;
const char* mqtt_server = "broker.hivemq.com";

WiFiClient espClient;
PubSubClient client(espClient);

void setup(){
  // set pin modes
  pinMode(LIGHT_SENSOR_PIN, INPUT);
  pinMode(TEMPERATURE_SENSOR_PIN, INPUT);
  // moisture sensor setup
  dht.begin();

  //terminal setup
  Serial.begin(9600);
  Serial.println("Works");
  

  // Data storage setup
  // if (!SPIFFS.begin(true)){
  //   Serial.println("An Error has occurred while mounting SPIFFS");
  //   return;
  // }
  // File file = SPIFFS.open("files/test.txt", FILE_READ);
  // if (!file) {
  //   Serial.println("Failed to open file for reading");
  //   return;
  // }
  // file.close();


  // wifi manager setup
  EEPROM.begin(PASSWORD_MAX_LENGTH + SSID_MAX_LENGTH);
  char password[PASSWORD_MAX_LENGTH + 1];
  char ssid[SSID_MAX_LENGTH + 1];
  
  // Read SSID from EEPROM
  for (int i = 0; i < SSID_MAX_LENGTH; i++) {
    ssid[i] = EEPROM.read(SSID_START_ADDRESS + i);
  }
  ssid[SSID_MAX_LENGTH] = '\0';

  // Read password from EEPROM
  for (int i = 0; i < PASSWORD_MAX_LENGTH; i++) {
    password[i] = EEPROM.read(PASSWORD_START_ADDRESS + i);
  }
  password[PASSWORD_MAX_LENGTH] = '\0';

  if (ssid[0] == '\0' || password[0] == '\0'){
    WiFiManager wm;
    if (!wm.autoConnect("Plant Wifi")) {
      Serial.println("Failed to connect");
      //blink led on board

      // Consider what to do if the connection fails, e.g., restart the ESP
      ESP.restart();
    } else {
      Serial.println("Connected to WiFi");
    }
  } else {
    // Connect to WiFi using stored credentials
    WiFi.begin(ssid, password);
    if (WiFi.waitForConnectResult() != WL_CONNECTED) {
      Serial.println("Failed to connect");
      // Consider what to do if the connection fails, e.g., restart the ESP
      ESP.restart();
    } else {
      Serial.println("Connected to WiFi");
    }
  }

  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.println("Connecting to WiFi..");
  }
  Serial.println("Connected to the WiFi network");
  Serial.println(WiFi.localIP());
  // MQTT setup
  client.setServer(mqtt_server, 1883);
}


std::map<std::string, std::string> dataPacketSensorData() {
  std::map<std::string, std::string> sensorData;  
  sensorData["temperature"] = String(dht.readTemperature()).c_str();
  sensorData["humidity"] = String(dht.readHumidity()).c_str();
  sensorData["light"] = String(analogRead(LIGHT_SENSOR_PIN)).c_str();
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
}

void saveCredentialsCallback(){
  String ssid = WiFi.SSID();
  String password = WiFi.psk();
  for(int i=0; i<SSID_MAX_LENGTH; i++){
    if (i < ssid.length()){
      EEPROM.write(SSID_START_ADDRESS + i, ssid[i]);
    } else {
      EEPROM.write(SSID_START_ADDRESS + i, '\0');
    }
  }
  for(int i=0; i<PASSWORD_MAX_LENGTH; i++){
    if (i < password.length()){
      EEPROM.write(PASSWORD_START_ADDRESS + i, password[i]);
    } else {
      EEPROM.write(PASSWORD_START_ADDRESS + i, '\0');
    }
  }
}
void reconnect(){
  while (!client.connected()){
    Serial.println("Reconnecting to MQTT...");
    if (client.connect("ESP32Client")){
      Serial.println("connected");
    } else {
      Serial.print("failed with state ");
      Serial.print(client.state());
      Serial.println("Trying again in 2 seconds");
      delay(2000);
    }
  }
}

void loop(){
  if (!client.connected()) {
    reconnect();
  }
  client.loop();
  
  // print out the values of the sensors
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();
  int light = analogRead(LIGHT_SENSOR_PIN);

  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Failed to read from DHT sensor!");
    return;
  }
  String sensorData = "Temperature: " + String(temperature) + ", Humidity: " + String(humidity) + ", Light: " + String(light);
  client.publish("sensor/data", sensorData.c_str());
}
