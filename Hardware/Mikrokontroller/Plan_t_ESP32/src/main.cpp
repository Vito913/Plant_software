#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WiFiManager.h>
#include <map>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include <EEPROM.h>
#include <PubSubClient.h>

// define where the pins are on the microcontroller
#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11
#define TEMPERATURE_SENSOR_PIN 35
#define LIGHT_SENSOR_PIN 33

// set up humidity sensor
DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

// Set up wifi password and ssid lengths
const int SSID_MAX_LENGTH = 32;
const int PASSWORD_MAX_LENGTH = 63;
const int SSID_START_ADDRESS = 0;
const int PASSWORD_START_ADDRESS = SSID_START_ADDRESS + SSID_MAX_LENGTH;

const char* mqtt_server = "broker.hivemq.com";

// Set up the wifi client to connect to the wifi network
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


  WiFiManager wm;
  if (!wm.autoConnect("Plant Wifi")) {
    Serial.println("Failed to connect");
    //blink led on board

    // Consider what to do if the connection fails, e.g., restart the ESP
    ESP.restart();
  } else {
    Serial.println("Connected to WiFi");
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

// creates a json object with the sensor data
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
  
  // print out the values of the sensors
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();
  int light = analogRead(LIGHT_SENSOR_PIN);
  int temperature2 = analogRead(TEMPERATURE_SENSOR_PIN);


  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Failed to read from DHT sensor!");
    return;
  }
  delay(2000);
  Serial.println("Temperature: " + String(temperature) + " C");
  Serial.println("Humidity: " + String(humidity) + " %");
  Serial.println("Light: " + String(light));
  Serial.println("Temperature2: " + String(temperature2));

  if (!client.connected()) {
    reconnect();
  }
  client.loop();
  
  String sensorData = "Temperature: " + String(temperature) + ", Humidity: " + String(humidity) + ", Light: " + String(light);
  client.publish("sensor/data", sensorData.c_str());

}
