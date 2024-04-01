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
#define CAPACITIVE_MOISTURE_SENSOR_PIN 34

// set up humidity sensor
DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

// Set up wifi password and ssid lengths
const int SSID_MAX_LENGTH = 32;
const int PASSWORD_MAX_LENGTH = 63;
const int SSID_START_ADDRESS = 0;
const int PASSWORD_START_ADDRESS = SSID_START_ADDRESS + SSID_MAX_LENGTH;

const char* mqtt_server = "192.168.0.142"; // IP address of the MQTT broker (change to wlan0 of server)
const int mqtt_port = 1884; // Port of the MQTT broker

// set up moisture constants
const int dry = 3508;
const int wet = 1350;


// Set up the wifi client to connect to the wifi network
WiFiClient espClient;
PubSubClient client(espClient);


void setup(){
  // set pin modes
  pinMode(LIGHT_SENSOR_PIN, INPUT);
  pinMode(TEMPERATURE_SENSOR_PIN, INPUT);
  pinMode(CAPACITIVE_MOISTURE_SENSOR_PIN, INPUT);
  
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
  client.setServer(mqtt_server, mqtt_port);
}

// creates a json object with the sensor data
String dataPacketSensorData() {
  int numReadings = 10;
  int total = 0;  
  for(int i = 0; i < numReadings; i++) {    
    int reading = analogRead(CAPACITIVE_MOISTURE_SENSOR_PIN);
    Serial.print("Reading ");
    Serial.print(i);
    Serial.print(": ");
    Serial.println(reading);
    total += reading;
    delay(100); // Wait for 100 milliseconds before the next reading
  }
  int averageMoisture = total / numReadings;
  int mappedMoisture = constrain(map(averageMoisture, dry, wet, 0, 100), 0, 100);
  std::map<std::string, float> sensorData;
  Serial.println(mappedMoisture);  
  sensorData["capacitive_moisture"] = mappedMoisture;
  sensorData["temperature"] = dht.readTemperature();
  sensorData["humidity"] = dht.readHumidity();
  sensorData["light"] = analogRead(LIGHT_SENSOR_PIN);
  
  // Create a StaticJsonDocument. The size should be large enough to hold your data.
  StaticJsonDocument<200> doc;

  // Copy the data from the map to the JsonDocument.
  for (const auto& pair : sensorData) {
    doc[pair.first.c_str()] = pair.second;
  }

  // Convert the JsonDocument to a string.
  String json;
  serializeJson(doc, json);
  return json;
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
  
  String json = dataPacketSensorData();

  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  client.publish("test", json.c_str());

}
