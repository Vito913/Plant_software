#ifndef FILESYSTEM_H
#define FILESYSTEM_H

#include <Arduino.h>

extern const char* initStatusFile;
extern const char* plantDataFile;
extern int plant_id;
extern String plant_name;
extern String plant_species;

void initFileSystem();
bool readInitStatus();
void writeInitStatus(bool status);
void readPlantData();
void writePlantData();
int getPlantId();

#endif
