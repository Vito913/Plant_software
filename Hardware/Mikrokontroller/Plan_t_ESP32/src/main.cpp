#include <Arduino.h>
#include "DHT.h"
#include <WiFi.h>
#include <WiFiManager.h>
#include <map>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include <PubSubClient.h>
#include <Wire.h>
////////////// Define the pins on the microcontroller //////////////

// define where the pins are on the microcontroller
#define HUMIDITY_SENSOR_PIN 32
#define DHTTYPE DHT11
#define LIGHT_SENSOR_PIN 33
#define CAPACITIVE_MOISTURE_SENSOR_PIN 34
#define SHOCK_SENSOR_PIN 36

#define BH1745_ADDR 0x38 // I2C address of BH1745
#define SDA_PIN 21 // Define SDA pin
#define SCL_PIN 22 // Define SCL pin

// BH1745 registers
#define BH1745_SYSTEM_CONTROL 0x40
#define BH1745_MODE_CONTROL1 0x41
#define BH1745_MODE_CONTROL2 0x42
#define BH1745_CLEAR_DATA_LSBs 0x50

// led pins (for feedback to user and debugging)
#define LED_PIN_RED 27
#define LED_PIN_GREEN 26
#define LED_PIN_YELLOW 25

////////////////////////// Define variables //////////////////////////


// set up humidity sensor
DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

// Function prototypes
void initBH1745();
uint16_t readBH1745Luminance();

// File paths for stored data
const char* initStatusFile = "/init_status.json";
const char* plantDataFile = "/plant_data.json";

// Variables for storing sensor data
bool initializationComplete = false;
unsigned long lastSensorPublish = 0;
const unsigned long sensorPublishInterval = 10000; // Publish sensor data every 10 seconds

// mqtt variables 
const char* mqtt_server = "plantagent.zapto.org"; // IP address of the MQTT broker (change to wlan0 of server)
const int mqtt_port = 1883; // Port of the MQTT broker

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

int prevShockVal = LOW;

// Set up the wifi client to connect to the wifi network
WiFiClient espClient;
PubSubClient client(espClient); 

////////////////////////// Helper functions //////////////////////////

// create a helper function that is used to blink the led a certain number of times
void blinkLed(int pin, int times, int delayTime){
  for (int i = 0; i < times; i++){
    digitalWrite(pin, HIGH);
    delay(delayTime);
    digitalWrite(pin, LOW);
    delay(delayTime);
  }
}

// additional light up function for all three LED-s
void blinkTripleLed(int times, int delayTime) {
  for (int i = 0; i < times; i++) {
    digitalWrite(LED_PIN_RED, HIGH);
    delay(delayTime);
    digitalWrite(LED_PIN_RED, LOW);
    digitalWrite(LED_PIN_YELLOW, HIGH);
    delay(delayTime);
    digitalWrite(LED_PIN_YELLOW, LOW);
    digitalWrite(LED_PIN_GREEN, HIGH);
    delay(delayTime);
    digitalWrite(LED_PIN_GREEN, LOW);
    delay(delayTime);
  }
}

// creates a json object with the sensor data
String dataPacketSensorData(int plant_id) {


  StaticJsonDocument<300> sensorData;
  

  // Light sensor data
  uint16_t luminance = readBH1745Luminance();
  float mappedLight = constrain(map(luminance, 0, 65535, 0, 100.0), 0, 100.0);
  sensorData["light_intensity"] = mappedLight;
  if (mappedLight >= 50.0) {
    sensorData["light_status"] = "Bright Light";
  } else if (mappedLight > 15.0) {
    sensorData["light_status"] = "Medium Light";
  } else {
    sensorData["light_status"] = "Low Light";
  }


  // Soil moisture data
  int reading = analogRead(CAPACITIVE_MOISTURE_SENSOR_PIN);
  float mappedMoisture = constrain(map(reading, dry, wet, 0, 100.0), 0, 100.0);
  sensorData["soil_moisture"] = mappedMoisture;

  // Temperature and humidity data
  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();
  if (isnan(temperature) || isnan(humidity)) {
    sensorData["temperature"] = NULL;
    sensorData["humidity"] = NULL;
    sensorData["comment"] = "Failed to read temperature and humidity";
  } else {
    sensorData["temperature"] = temperature;
    sensorData["humidity"] = humidity;
  }

  sensorData["plant_id"] = plant_id;

  String json;
  serializeJson(sensorData, json);
  return json;
}

// create a helper function that reads the initialization status from the file system
bool readInitStatus(){
    if (SPIFFS.exists(initStatusFile)){
        File file = SPIFFS.open(initStatusFile, FILE_READ);
        if (!file){
            Serial.println("Failed to open file for reading");
            return false;
        }
        if (file) {
            DynamicJsonDocument doc(64);
            DeserializationError error = deserializeJson(doc, file);
            file.close();
            if (!error) {
                return doc["initialized"].as<bool>();
            }
        }
    }
    return false;
}

// create a helper function that writes the initialization status to the file system
void writeInitStatus(bool status){
    File file = SPIFFS.open(initStatusFile, "w");
    if (file){
        DynamicJsonDocument doc(64);
        doc["initialized"] = status;
        serializeJson(doc, file);
        file.close();
        Serial.println("Init status has been updated");
    }
}

// create a helper function that reads the plant data from the file system
void readPlantData(){
    if (SPIFFS.exists(plantDataFile)){
        File file = SPIFFS.open(plantDataFile,"r");
        if (file) {
            DynamicJsonDocument doc(1024);
            DeserializationError error = deserializeJson(doc, file);
            file.close();
            if (!error) {
                plant_id = doc["plant_id"].as<int>();
                plant_name = doc["plant_name"].as<String>();
                plant_species = doc["plant_species"].as<String>();
                Serial.println("Plant data has been read");
            }
        }
    }
}

// create a helper function that writes the plant data to the file system
void writePlantData() {
  File file = SPIFFS.open(plantDataFile, "w");
  if (file) {
    DynamicJsonDocument doc(1024);
    doc["plant_id"] = plant_id;
    doc["plant_name"] = plant_name;
    doc["plant_species"] = plant_species;
    serializeJson(doc, file);
    file.close();
    Serial.println("Plant data saved to file");
  }
}
// reads the plant data from the topic and saves it to the file system
void callback(char* topic, byte* payload, unsigned int length){
    Serial.print("Message arrived [");
    Serial.print(topic);
    Serial.print("] ");
    String message;
    for (int i = 0; i < length; i++){
        message += (char)payload[i];
    }
    Serial.println(message);
    if (strcmp(topic,"init")==0){
        DynamicJsonDocument doc(1024);
        DeserializationError error = deserializeJson(doc, message);
        if (error){
            Serial.print("Failed to parse message");
            return;
        }
        plant_id = doc["plant_id"].as<int>();
        plant_name = doc["plant_name"].as<String>();
        plant_species = doc["plant_species"].as<String>();
        File file = SPIFFS.open(plantDataFile, "w");
        if (!file)
        {
            Serial.println("Failed to open file for writing");
            return;
        }
        serializeJson(doc, file);
        file.close();
        Serial.println("Plant data has been updated");
        initializationComplete = true;
        writePlantData();
        writeInitStatus(true);
        blinkLed(LED_PIN_GREEN, 3, 300);
    }
}

void initBH1745() {
  Wire.begin(SDA_PIN, SCL_PIN);
  
  // Initialize BH1745
  Wire.beginTransmission(BH1745_ADDR);
  Wire.write(BH1745_SYSTEM_CONTROL);
  Wire.write(0x80); // Enable measurement
  Wire.endTransmission();
  
  // Set measurement time to 320ms
  Wire.beginTransmission(BH1745_ADDR);
  Wire.write(BH1745_MODE_CONTROL1);
  Wire.write(0x02); // 320ms measurement time
  Wire.endTransmission();
  
  // Enable RGBC measurement
  Wire.beginTransmission(BH1745_ADDR);
  Wire.write(BH1745_MODE_CONTROL2);
  Wire.write(0x10); // RGBC measurement active
  Wire.endTransmission();
}

uint16_t readBH1745Luminance() {
  uint16_t clear;
  
  Wire.beginTransmission(BH1745_ADDR);
  Wire.write(BH1745_CLEAR_DATA_LSBs);
  Wire.endTransmission(false);
  
  Wire.requestFrom(BH1745_ADDR, 2);
  
  if(Wire.available() >= 2) {
    clear = Wire.read() | (Wire.read() << 8);
  }
  
  return clear;
}

// reconnect to the mqtt broker
void reconnect() {
  int attempts = 0;
  while (!client.connected() && attempts < 5) {
    Serial.println("Attempting MQTT connection...");
    if (client.connect("ESP32Client")) {
      Serial.println("connected");
      blinkLed(LED_PIN_GREEN, 2, 500);
      client.subscribe("init");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      blinkLed(LED_PIN_RED, 1, 1000);
      attempts++;
    }
  }
  if (attempts >= 5) {
    blinkTripleLed(3, 200);  // Triple LED blink for MQTT connection failure
  }
}


////////////////////////// Setup functions //////////////////////////

void setup(){
    // set sensor pins to input
    pinMode(LIGHT_SENSOR_PIN, INPUT);
    pinMode(CAPACITIVE_MOISTURE_SENSOR_PIN, INPUT);
    pinMode(SHOCK_SENSOR_PIN, INPUT);

    // set led pins to output
    pinMode(LED_PIN_RED, OUTPUT);
    pinMode(LED_PIN_GREEN, OUTPUT);
    pinMode(LED_PIN_YELLOW, OUTPUT);

    // moisture sensor setup
    dht.begin();
    
    // Initialize BH1745
    initBH1745();

    //terminal setup
    Serial.begin(9600);
    
    // Initialize SPIFFS
    if (!SPIFFS.begin(true)) {
      Serial.println("An Error has occurred while mounting SPIFFS");
      blinkLed(LED_PIN_RED, 5, 200);  // Rapid red blinks for SPIFFS error
      return;
    }
    // Read the initialization status from the file system
    initializationComplete = readInitStatus();
    if (initializationComplete) {
      readPlantData();
      blinkLed(LED_PIN_GREEN, 2, 500);  // Two green blinks for successful init
    } else {
      blinkLed(LED_PIN_YELLOW, 2, 500);  // Two yellow blinks for pending init
    }

    // Set up the wifi manager
    WiFiManager wm;
    if (!wm.autoConnect("Plant Wifi")) {
      Serial.println("Failed to connect");
      //blink led on board
      blinkLed(LED_PIN_RED, 3, 250);
      // Consider what to do if the connection fails, e.g., restart the ESP
      ESP.restart();
    } else {
      Serial.println("Connected to WiFi");
        blinkLed(LED_PIN_GREEN, 3, 250);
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
    // Creates callback function for when a message is received
    client.setCallback(callback);
}   

////////////////////////// Main loop //////////////////////////

void loop(){
    if (!client.connected()){
        reconnect();
    }
    client.loop();

    if (!initializationComplete){
        client.publish("start","start");
        Serial.println("Published start message");
        blinkLed(LED_PIN_YELLOW, 2, 300);
        delay(5000);
        return;
    }
    unsigned long currentMillis = millis();
    if (currentMillis - lastSensorPublish >= sensorPublishInterval){
        lastSensorPublish = currentMillis;
        String json = dataPacketSensorData(plant_id);
        Serial.println("Publishing sensor data: " + json);
        if (client.publish("sensors", json.c_str())) {
            blinkLed(LED_PIN_GREEN, 1, 100);  // Quick green blink for successful publish
        } else {
            blinkLed(LED_PIN_RED, 1, 100);  // Quick red blink for failed publish
        }
    }

    int shockVal = digitalRead(SHOCK_SENSOR_PIN);
    if (shockVal != prevShockVal){
        if (shockVal == HIGH){
            if (client.publish("shock", "shock")) {
              Serial.println("Shock detected and published");
              blinkLed(LED_PIN_RED, 2, 200);  // Two quick red blinks for shock
            } else {
              blinkLed(LED_PIN_RED, 3, 200);  // Three quick red blinks for failed shock publish
            }
        }
        prevShockVal = shockVal;
    }
}