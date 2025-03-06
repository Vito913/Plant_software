#include <Arduino.h>      // Required for basic Arduino functionality
#include <WiFi.h>        // Required for WiFi functionality
#include <WiFiManager.h> // Required for WiFi manager functionality
#include <PubSubClient.h> // Required for MQTT functionality
#include <ArduinoJson.h> // Required for JSON handling in callback
#include "sensors.h"     // Required for sensor functionality
#include "led.h"        // Required for LED functionality
#include "filesystem.h" // Required for filesystem functionality

// Variables for storing sensor data
bool initializationComplete = false;
unsigned long lastSensorPublish = 0;
const unsigned long sensorPublishInterval = 10000;

// mqtt variables 
const char* mqtt_server = "plantagent.zapto.org";
const int mqtt_port = 1883;

WiFiClient espClient;
PubSubClient client(espClient); 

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
        JsonDocument doc;
        DeserializationError error = deserializeJson(doc, message);
        if (error){
            Serial.print("Failed to parse message");
            return;
        }
        plant_id = doc["plant_id"].as<int>();
        plant_name = doc["plant_name"].as<String>();
        plant_species = doc["plant_species"].as<String>();
        writePlantData();  // Use filesystem function
        initializationComplete = true;
        writeInitStatus(true);  // Use filesystem function
        blinkLed(LED_PIN_GREEN, 3, 300);
    }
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
    blinkLed(LED_PIN_RED,3, 200);  // Triple LED blink for MQTT connection failure
  }
}

void setup(){
    initLEDs();
    initSensors();
    Serial.begin(9600);
    
    initFileSystem();  // Initialize filesystem
    
    // Read the initialization status from the file system
    initializationComplete = readInitStatus();
    if (initializationComplete) {
        readPlantData();
        blinkLed(LED_PIN_GREEN, 2, 500);
    } else {
        blinkLed(LED_PIN_YELLOW, 2, 500);
    }

    // Set up the wifi manager
    WiFiManager wm;

    wm.setConfigPortalTimeout(180);
    if (!wm.autoConnect("Plant Wifi")) {
      Serial.println("Failed to connect via WiFi Manager.");
      //blink led on board
      blinkLed(LED_PIN_RED, 3, 250);
      ESP.restart();
    } else {
      Serial.println("Connected to WiFi via WiFi Manager.");
      blinkLed(LED_PIN_GREEN, 3, 250);
    }
    
    while (WiFi.status() != WL_CONNECTED) {
      delay(1000);
      Serial.println("Connecting to WiFi..");
      blinkLed(LED_PIN_YELLOW, 1, 1000);
    }
    Serial.println("Connected to the WiFi network");
    blinkTripleLed(2, 200);
    Serial.println(WiFi.localIP());
    // MQTT setup
    client.setServer(mqtt_server, mqtt_port);
    // Creates callback function for when a message is received
    client.setCallback(callback);
    Serial.println("MQTT setup complete. Ready for communication.");
}   

void loop(){
    if (!client.connected()){
        Serial.println("MQTT client not connected. Attempting reconnect...");
        reconnect();
    }
    client.loop();

    if (!initializationComplete){
        Serial.println("Initialization not complete, publishing start message...");
        client.publish("start","start");
        Serial.println("Published start message");
        blinkLed(LED_PIN_GREEN, 2, 300);
        delay(4000);
        return;
    }
    unsigned long currentMillis = millis();
    if (currentMillis - lastSensorPublish >= sensorPublishInterval){
        lastSensorPublish = currentMillis;

        String json = dataPacketSensorData(plant_id);
        Serial.println("Publishing sensor data: " + json);
        if (client.publish("sensors", json.c_str())) {
            Serial.println("Sensor data published successfully.");
            blinkLed(LED_PIN_GREEN, 1, 100);  
        } else {
            Serial.println("Failed to publish sensor data.");
            blinkLed(LED_PIN_RED, 1, 100);  
        }
    }

    int shockVal = digitalRead(SHOCK_SENSOR_PIN);
    if (shockVal != prevShockVal){
        if (shockVal == HIGH){
            if (client.publish("shock", "shock")) {
              Serial.println("Shock detected and published");
              blinkLed(LED_PIN_YELLOW, 2, 200);  
            } else {
              blinkLed(LED_PIN_RED, 3, 200);  
              Serial.println("Failed to publish shock");
            }
        }
        prevShockVal = shockVal;
    }
}