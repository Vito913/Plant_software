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


// light pin shenanigans

// Constants for lux calculation
#define BH1745_MAX_LUX 40000.0  // Maximum lux rating from datasheet
#define BH1745_SENSITIVITY_FACTOR 0.005  // Minimum lux/step from datasheet
#define BH1745_MODE_CONTROL3 0x44
#define BH1745_RED_DATA_LSBs 0x50
#define BH1745_RED_DATA_MSBs 0x51
#define BH1745_GREEN_DATA_LSBs 0x52
#define BH1745_GREEN_DATA_MSBs 0x53
#define BH1745_BLUE_DATA_LSBs 0x54
#define BH1745_BLUE_DATA_MSBs 0x55
#define BH1745_CLEAR_DATA_LSBs 0x56
#define BH1745_CLEAR_DATA_MSBs 0x57
#define BH1745_SYSTEM_CONTROL 0x40
#define BH1745_MODE_CONTROL1 0x41
#define BH1745_MODE_CONTROL2 0x42
#define SAMPLES_TO_AVERAGE 3  // Number of samples to average
#define MIN_VALID_READING 1  // Minimum valid reading to consider
#define LUX_CALIBRATION_FACTOR 5.0  // Calibration factor for lux calculation

// BH1745 I2C address and pins
#define BH1745_ADDR 0x38 // I2C address of BH1745
#define SDA_PIN 21 // Define SDA pin
#define SCL_PIN 22 // Define SCL pin

// BH1745 registers


// led pins (for feedback to user and debugging)
#define LED_PIN_RED 27
#define LED_PIN_GREEN 25
#define LED_PIN_YELLOW 26

////////////////////////// Define variables //////////////////////////

///// light constants /////

// Gain values from datasheet
const float GAIN_X1 = 1.0;
const float GAIN_X2 = 2.0;
const float GAIN_X16 = 16.0;

// Measurement time values in ms
const float TIME_160MS = 160.0;
const float TIME_320MS = 320.0;
const float TIME_640MS = 640.0;
const float TIME_1280MS = 1280.0;
const float TIME_2560MS = 2560.0;
const float TIME_5120MS = 5120.0;

struct SensorReadings {
    uint16_t red;
    uint16_t green;
    uint16_t blue;
    uint16_t clear;
};
struct LightData {
    uint16_t red;
    uint16_t green;
    uint16_t blue;
    uint16_t clear;
    float lux;              // Actual lux value
    float colorTemp;        // Color temperature in Kelvin
    String dominantColor;
    float rgb_ratio[3];     // Normalized RGB ratios
};



// set up humidity sensor
DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

// Function prototypes
void initBH1745();
uint16_t readBH1745Luminance();
LightData readBH1745Data();  

// File paths for stored data
const char* initStatusFile = "/init_status.json";
const char* plantDataFile = "/plant_data.json";

// Variables for storing sensor data
bool initializationComplete = false;
unsigned long lastSensorPublish = 0;
const unsigned long sensorPublishInterval = 10000; // Publish sensor data every 10 seconds

// mqtt variables 
const char* mqtt_server = "plantagent.zapto.org"; // IP address of the MQTT broker 
const int mqtt_port = 1883; // Port of the MQTT broker

// set up moisture constants
const int dry = 3058;
const int wet = 1050;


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



void dumpI2CRegister(uint8_t reg) {
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(reg);
    Wire.endTransmission(false);
    uint8_t address = BH1745_ADDR;
    uint8_t size = 1;
    Wire.requestFrom(address, size);
    
    if(Wire.available()) {
        uint8_t value = Wire.read();
        Serial.printf("Register 0x%02X = 0x%02X\n", reg, value);
    } else {
        Serial.printf("Failed to read register 0x%02X\n", reg);
    }
}

// create a helper function that reads the initialization status from the file system
bool readInitStatus(){
    if (SPIFFS.exists(initStatusFile)){
        File file = SPIFFS.open(initStatusFile, FILE_READ);
        if (!file){
            Serial.println("Failed to open file for reading");
            blinkLed(LED_PIN_RED, 3, 100);
            return false;

        }
        if (file) {
            JsonDocument doc;
            DeserializationError error = deserializeJson(doc, file);
            blinkLed(LED_PIN_GREEN, 2, 100);
            file.close();
            if (!error) {
                return doc["initialized"].as<bool>();
            }
        }
    }
    return false;
}

// Function to check if I2C write was successful
bool writeRegister(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(reg);
    Wire.write(value);
    return (Wire.endTransmission() == 0);
}

// Function to check sensor presence
bool checkSensor() {
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(BH1745_SYSTEM_CONTROL);
    if (Wire.endTransmission() != 0) {
        Serial.println("BH1745 not found!");

        return false;
    }
    return true;
}
// create a helper function that writes the initialization status to the file system
void writeInitStatus(bool status){
    File file = SPIFFS.open(initStatusFile, "w");
    if (file){
        JsonDocument doc;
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
            JsonDocument doc;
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
    JsonDocument doc;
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
        JsonDocument doc;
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


// Update the initialization function
void initBH1745() {
    Wire.begin(SDA_PIN, SCL_PIN);
    delay(50);  // Give some time for I2C to stabilize
    
    if (!checkSensor()) {
        Serial.println("Failed to find BH1745 sensor!");
        return;
    }
    
    Serial.println("BH1745 found!");
    
    // Software reset
    if (!writeRegister(BH1745_SYSTEM_CONTROL, 0x80)) {
        Serial.println("Failed to reset sensor!");
        return;
    }
    delay(10);
    
    // Start with higher gain (16x) for better sensitivity
    if (!writeRegister(BH1745_MODE_CONTROL2, 0x12)) { // 16x gain with RGBC active
        Serial.println("Failed to set gain!");
        return;
    }
    
    // Set 160ms measurement time
    if (!writeRegister(BH1745_MODE_CONTROL1, 0x00)) {
        Serial.println("Failed to set measurement time!");
        return;
    }
    
    // Set manufacturer recommended mode
    if (!writeRegister(BH1745_MODE_CONTROL3, 0x02)) {
        Serial.println("Failed to set recommended mode!");
        return;
    }

    // Debug: Read back registers to verify settings
    Serial.println("Reading back register values:");
    dumpI2CRegister(BH1745_SYSTEM_CONTROL);
    dumpI2CRegister(BH1745_MODE_CONTROL1);
    dumpI2CRegister(BH1745_MODE_CONTROL2);
    dumpI2CRegister(BH1745_MODE_CONTROL3);
    
    Serial.println("BH1745 initialized successfully!");
}


// You might also want to update getSingleReading() to use the same pattern:
SensorReadings getSingleReading() {
    SensorReadings reading = {0, 0, 0, 0};
    
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(BH1745_RED_DATA_LSBs);
    if (Wire.endTransmission(false) != 0) {
        Serial.println("Failed to start color read!");
        return reading;
    }
    
    // Fix: specify the types explicitly
    uint8_t address = BH1745_ADDR;
    uint8_t size = 8;
    if (Wire.requestFrom(address, size) != 8) {
        Serial.println("Failed to read complete color data!");
        return reading;
    }
    
    uint8_t buffer[8];
    for(int i = 0; i < 8; i++) {
        buffer[i] = Wire.read();
    }
    
    reading.red = buffer[0] | (buffer[1] << 8);
    reading.green = buffer[2] | (buffer[3] << 8);
    reading.blue = buffer[4] | (buffer[5] << 8);
    reading.clear = buffer[6] | (buffer[7] << 8);
    
    // Debug print raw values
    Serial.printf("Raw Reading - R: %u, G: %u, B: %u, C: %u\n", 
                 reading.red, reading.green, reading.blue, reading.clear);
    
    return reading;
}

LightData readBH1745Data() {
    LightData data = {};
    static uint8_t currentGain = 2; // Start with 16x gain
    const float gainValues[] = {GAIN_X1, GAIN_X2, GAIN_X16};
    
    // Average multiple readings
    SensorReadings avgReading = {0, 0, 0, 0};
    int validReadings = 0;
    
    for(int i = 0; i < SAMPLES_TO_AVERAGE; i++) {
        SensorReadings reading = getSingleReading();
        // Accept any non-zero reading
        if(reading.clear > 0 || reading.red > 0 || reading.green > 0 || reading.blue > 0) {
            avgReading.red += reading.red;
            avgReading.green += reading.green;
            avgReading.blue += reading.blue;
            avgReading.clear += reading.clear;
            validReadings++;
        }
        delay(5); // Shorter delay between readings
    }
    
    if(validReadings > 0) {
        data.red = avgReading.red / validReadings;
        data.green = avgReading.green / validReadings;
        data.blue = avgReading.blue / validReadings;
        data.clear = avgReading.clear / validReadings;
        
        // Auto-gain adjustment with wider thresholds
        bool needGainChange = false;
        if (data.clear > 50000 && currentGain > 0) {  // Less sensitive to brightness
            currentGain--;
            needGainChange = true;
            Serial.println("Decreasing gain - too bright");
        } else if (data.clear < 100 && currentGain < 2) {  // More sensitive to darkness
            currentGain++;
            needGainChange = true;
            Serial.println("Increasing gain - too dark");
        }
        
        if (needGainChange) {
            uint8_t gainSetting = 0x10 | (currentGain << 1);
            if(writeRegister(BH1745_MODE_CONTROL2, gainSetting)) {
                delay(200);
                return readBH1745Data();
            }
        }
        
        // Calculate lux with adjusted formula
        float gainFactor = gainValues[currentGain];
        data.lux = ((float)data.clear * (BH1745_MAX_LUX / 65535.0) * 
                    (160.0 / TIME_160MS) * (1.0 / gainFactor)) * LUX_CALIBRATION_FACTOR;
        
        // Calculate RGB ratios with improved accuracy
        float total = data.red + data.green + data.blue;
        if (total > MIN_VALID_READING * 3) {  // Ensure we have significant color data
            data.rgb_ratio[0] = data.red / total;
            data.rgb_ratio[1] = data.green / total;
            data.rgb_ratio[2] = data.blue / total;
            
            // Improved color temperature calculation
            if (data.red > MIN_VALID_READING) {
                float x = data.green / (float)data.red;
                float y = data.blue / (float)data.red;
                data.colorTemp = 449.0f * powf(x + 1.1858f, -2.718f) * powf(y + 0.044f, -0.5f) + 2000.0f;
                
                // Clamp color temperature to realistic values
                if(data.colorTemp < 1000.0f) data.colorTemp = 1000.0f;
                if(data.colorTemp > 15000.0f) data.colorTemp = 15000.0f;
            }
            
            // Improved dominant color detection with thresholds
            float maxRatio = max(max(data.rgb_ratio[0], data.rgb_ratio[1]), data.rgb_ratio[2]);
            const float COLOR_THRESHOLD = 0.38; // Threshold for determining dominant color
            
            if (maxRatio >= COLOR_THRESHOLD) {
                if (data.rgb_ratio[0] == maxRatio && data.red > MIN_VALID_READING) {
                    data.dominantColor = "Red";
                } else if (data.rgb_ratio[1] == maxRatio && data.green > MIN_VALID_READING) {
                    data.dominantColor = "Green";
                } else if (data.rgb_ratio[2] == maxRatio && data.blue > MIN_VALID_READING) {
                    data.dominantColor = "Blue";
                }
            } else {
                if (data.colorTemp < 3500) {
                    data.dominantColor = "Warm White";
                } else if (data.colorTemp < 5500) {
                    data.dominantColor = "Natural White";
                } else {
                    data.dominantColor = "Cool White";
                }
            }
        } else {
            Serial.println("No valid readings to process");
        }
    }
    
    // Detailed debug output
    Serial.println("\n=== Light Sensor Debug Info ===");
    Serial.printf("Raw Values (Gain: %dx):\n", currentGain == 2 ? 16 : (currentGain == 1 ? 2 : 1));
    Serial.printf("Red: %u\nGreen: %u\nBlue: %u\nClear: %u\n", 
                 data.red, data.green, data.blue, data.clear);
    Serial.printf("Calculated Values:\n");
    Serial.printf("Lux: %.2f\n", data.lux);
    Serial.printf("Color Temp: %.2f K\n", data.colorTemp);
    Serial.printf("RGB Ratios: R=%.3f, G=%.3f, B=%.3f\n", 
                 data.rgb_ratio[0], data.rgb_ratio[1], data.rgb_ratio[2]);
    Serial.printf("Dominant Color: %s\n", data.dominantColor.c_str());
    Serial.println("===========================\n");
    
    return data;
}


// Add this function implementation
uint16_t readBH1745Luminance() {
    // Read clear channel data (used for basic luminance)
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(BH1745_CLEAR_DATA_LSBs);
    Wire.endTransmission(false);
    
    Wire.requestFrom(BH1745_ADDR, 2);
    uint16_t clear = Wire.read() | (Wire.read() << 8);
    
    return clear;
}


String dataPacketSensorData(int plant_id) {
    JsonDocument sensorData;  // Increased size for additional data
    
    // Get  light data
    LightData lightData = readBH1745Data();
    
    // Add all light-related data to JSON
    sensorData["light_lux"] = lightData.lux;
    sensorData["light_rgb"]["red"] = lightData.red;
    sensorData["light_rgb"]["green"] = lightData.green;
    sensorData["light_rgb"]["blue"] = lightData.blue;
    sensorData["light_rgb"]["clear"] = lightData.clear;
    sensorData["color_temperature"] = lightData.colorTemp;
    sensorData["dominant_color"] = lightData.dominantColor;
    
    // Categorize light levels based on lux values
    if (lightData.lux >= 20000) {
        sensorData["light_status"] = "Direct Sunlight";
    } else if (lightData.lux >= 10000) {
        sensorData["light_status"] = "Bright Indirect Light";
    } else if (lightData.lux >= 2000) {
        sensorData["light_status"] = "Medium Indirect Light";
    } else if (lightData.lux >= 500) {
        sensorData["light_status"] = "Low Light";
    } else {
        sensorData["light_status"] = "Very Low Light";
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
    
    delay(1000);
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
    blinkTripleLed(2, 200);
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
        blinkLed(LED_PIN_GREEN, 2, 300);
        delay(5000);
        return;
    }
    unsigned long currentMillis = millis();
    if (currentMillis - lastSensorPublish >= sensorPublishInterval){
        lastSensorPublish = currentMillis;
        String json = dataPacketSensorData(plant_id);
        Serial.println("Publishing sensor data: " + json);
        if (client.publish("sensors", json.c_str())) {
            blinkLed(LED_PIN_GREEN, 1, 100);  
        } else {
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