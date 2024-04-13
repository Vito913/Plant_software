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
#define LIGHT_SENSOR_PIN 33
#define CAPACITIVE_MOISTURE_SENSOR_PIN 34
// #define SHOCK_SENSOR_PIN 36
// led pins (for feedback to user and debugging)
#define LED_PIN_RED 27
#define LED_PIN_GREEN 26
#define LED_PIN_YELLOW 25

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

// set up light constraints
const int maxLight = 4095;
const int minLight = 3300;

// set up plant information
int plant_id;
String plant_name;
String plant_species;

///int prevShockVal = LOW;

// Set up the wifi client to connect to the wifi network
WiFiClient espClient;
PubSubClient client(espClient); 

// create a helper function that is used to blink the led a certain number of times 
void blinkLed(int pin, int times, int delayTime){
  for (int i = 0; i < times; i++){
    digitalWrite(pin, HIGH);
    delay(delayTime);
    digitalWrite(pin, LOW);
    delay(delayTime);
  }
}

void callback(char* topic, byte* payload, unsigned int length){
  Serial.print("Message arrived [");
  Serial.print(topic);
  Serial.print("] ");
  String message;
  for (int i = 0; i < length; i++){
    message += (char)payload[i];
  }
  Serial.println(message);
  // check if the message is to change the plant id
  if (message.startsWith("{")){
    DynamicJsonDocument doc(1024);
    DeserializationError error = deserializeJson(doc, message);
    if (error){
      Serial.print("Failed to parse message");
      return;
    }
    plant_id = doc["plant_id"].as<int>();
    plant_name = doc["plant_name"].as<String>();
    plant_species = doc["plant_species"].as<String>();
    // write the new plant id to the file
    File file = SPIFFS.open("/files/init.json", "w");
    if (!file){
      Serial.println("Failed to open file for writing");
      return;
    }
    serializeJson(doc, file);
    file.close();
    Serial.println("Plant id has been updated");
    blinkLed(LED_PIN_GREEN, 1, 300);
    blinkLed(LED_PIN_YELLOW, 1, 300);
    blinkLed(LED_PIN_RED, 1, 300);
  }
}

void setup(){
  // set sensor pins to input
  pinMode(LIGHT_SENSOR_PIN, INPUT);
  pinMode(CAPACITIVE_MOISTURE_SENSOR_PIN, INPUT);


  // set led pins to output
  pinMode(LED_PIN_RED, OUTPUT);
  pinMode(LED_PIN_GREEN, OUTPUT);
  pinMode(LED_PIN_YELLOW, OUTPUT);

  // moisture sensor setup
  dht.begin();

  //terminal setup
  Serial.begin(9600);
  

  // file storage setup
  if (!SPIFFS.begin(true)){
    Serial.println("An Error has occurred while mounting SPIFFS");
    return;
  }
  if(!SPIFFS.exists("/files/init.json")){
    Serial.println("Config file does not exist");
    File configFile = SPIFFS.open("/files/init.json", "w");
    if (!configFile){
      Serial.println("Failed to create file");
    }
    configFile.close();
  }
  // check if file is there and read it
  // if its empty, then write to it
  // if its not empty, then read from it
  File file = SPIFFS.open("/files/text.json", "r");
  if (!file){
    blinkLed(LED_PIN_YELLOW, 3, 250);
    Serial.println("Failed to open file for reading");
  }
  if (file.size() == 0){
    blinkLed(LED_PIN_YELLOW, 3, 250);
    Serial.println("File is empty");
  }
  else {
    size_t size = file.size();
    std::unique_ptr<char[]> buf(new char[size]);
    file.readBytes(buf.get(), size);
    DynamicJsonDocument doc(1024);
    deserializeJson(doc, buf.get());
    plant_id = doc["plant_id"];
    String plant_name = doc["plant_name"];
    String plant_species = doc["plant_species"];
  }

  WiFiManager wm;
  if (!wm.autoConnect("Plant Wifi")) {
    Serial.println("Failed to connect");
    //blink led on board
    blinkLed(LED_PIN_RED, 3, 250);
    // Consider what to do if the connection fails, e.g., restart the ESP
    ESP.restart();
  } else {
    Serial.println("Connected to WiFi");
  }
  
  while (WiFi.status() != WL_CONNECTED) {
    delay(1000);
    Serial.println("Connecting to WiFi..");
    blinkLed(LED_PIN_YELLOW, 1, 1000);
  }
  Serial.println("Connected to the WiFi network");
  blinkLed(LED_PIN_GREEN, 3, 250);
  Serial.println(WiFi.localIP());
  // MQTT setup
  client.setServer(mqtt_server, mqtt_port);
  client.setCallback(callback);
}

// creates a json object with the sensor data
String dataPacketSensorData(int plant_id) {
  // information from the soil moisture sensor
  int reading = analogRead(CAPACITIVE_MOISTURE_SENSOR_PIN);
  // map the moisture reading to a percentage
  int mappedMoisture = constrain(map(reading, dry, wet, 0, 100), 0, 100);
  
  // information from the DHT sensor
  int temperature = dht.readTemperature();
  int humidity = dht.readHumidity();

  // information from the light sensor
  int light = analogRead(LIGHT_SENSOR_PIN);
  int mappedLight = constrain(map(light, minLight, maxLight, 0, 100), 0, 100);
  
  StaticJsonDocument<200> sensorData;
  
  JsonArray lightData = sensorData.createNestedArray("lightData");

  // get proper light data
  if (mappedLight >= 50){
    lightData.add("Bright Light");
    lightData.add(mappedLight);
  } else if (mappedLight > 15){
    lightData.add("Medium Light");
    lightData.add(mappedLight);
  } else {
    lightData.add("Low Light");
    lightData.add(mappedLight);
  }

  // add the rest of the data to the json object
  sensorData["capacitive_moisture"] = mappedMoisture;
  sensorData["temperature"] = temperature;
  sensorData["humidity"] = humidity;
  sensorData["plant_id"] = plant_id;
  // Convert the JsonDocument to a string.
  String json;
  serializeJson(sensorData, json);
  return json;
}



void reconnect(){
  while (!client.connected()){
    Serial.println("Reconnecting to MQTT...");
    if (client.connect("ESP32Client")){
      Serial.println("connected");
      blinkLed(LED_PIN_GREEN, 2, 500);
    } else {
      Serial.print("failed with state ");
      Serial.print(client.state());
      Serial.println("Trying again in 2 seconds");
      blinkLed(LED_PIN_RED, 1, 1000);
    }
  }
}


void loop(){
  
  if (!client.connected()) {
    reconnect();
    // reconnected
    blinkLed(LED_PIN_GREEN, 2, 500);
    client.subscribe("init");
  }
  client.loop();

  // int currentShockVal = digitalRead(SHOCK_SENSOR_PIN);
  // if (currentShockVal != prevShockVal){
  //  if (currentShockVal == HIGH){
  //    client.publish("shock", "shock");
  //    Serial.println("Shock detected");
  //    currentShockVal = LOW;
  //  }
  //  prevShockVal = currentShockVal;
  // }
  // if i can open the file on the microcontroller start sending data 

  if (SPIFFS.exists("/files/init.json")){
    String json = dataPacketSensorData(plant_id);
    Serial.println(json.c_str());
    client.publish("sensors", json.c_str());
  }
  else {
    client.publish("start", "start");
    Serial.println("Begin start sequence");
    blinkLed(LED_PIN_RED, 1, 300);
    blinkLed(LED_PIN_YELLOW, 1, 300);
    blinkLed(LED_PIN_GREEN, 1, 300);
  }
}

