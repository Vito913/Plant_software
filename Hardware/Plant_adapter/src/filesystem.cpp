#include "filesystem.h"
#include "led.h"
#include <SPIFFS.h>
#include <ArduinoJson.h>

const char* initStatusFile = "/init_status.json";
const char* plantDataFile = "/plant_data.json";

int plant_id;
String plant_name;
String plant_species;

void initFileSystem() {
    if (!SPIFFS.begin(true)) {
        Serial.println("Error mounting SPIFFS, check flash integrity.");
        Serial.println("An Error has occurred while mounting SPIFFS");
        blinkLed(LED_PIN_RED, 5, 200);
        return;
    } else {
        Serial.println("SPIFFS mounted successfully.");
    }
}

bool readInitStatus() {
    if (SPIFFS.exists(initStatusFile)) {
        File file = SPIFFS.open(initStatusFile, FILE_READ);
        if (!file) {
            Serial.println("Failed to open file for reading");
            blinkLed(LED_PIN_RED, 3, 100);
            return false;
        }
        JsonDocument doc;
        DeserializationError error = deserializeJson(doc, file);
        blinkLed(LED_PIN_GREEN, 2, 100);
        file.close();
        if (!error) {
            return doc["initialized"].as<bool>();
        }
    }
    return false;
}

void writeInitStatus(bool status) {
    File file = SPIFFS.open(initStatusFile, "w");
    if (file) {
        JsonDocument doc;
        doc["initialized"] = status;
        serializeJson(doc, file);
        file.close();
        Serial.println("Init status has been updated");
    }
}

void readPlantData() {
    Serial.println("Reading plant data from filesystem...");
    if (SPIFFS.exists(plantDataFile)) {
        File file = SPIFFS.open(plantDataFile, "r");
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
    Serial.println("Finished reading plant data.");
}

void writePlantData() {
    Serial.println("Writing plant data to filesystem...");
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
    Serial.println("Plant data written successfully.");
}

int getPlantId() {
    return plant_id;
}
