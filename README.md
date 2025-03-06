# Plant_software

## Description

A smart plant monitoring and interaction system that combines hardware sensors with an intelligent software backend to create personalized plant interactions through AI agents.

## System Overview

This project creates an IoT-based plant monitoring system with advanced AI capabilities:

- **Hardware sensors** collect environmental data (temperature, humidity, soil moisture, light)
- **AI agents** with emotional modeling interpret plant conditions and communicate with users
- **Mobile application** provides interface for users to interact with their plants

## Repository Structure

### Hardware

- **Plant_adapter/**: Main microcontroller firmware for connecting plant sensors to the system
- **calibration/**: Tools and firmware for calibrating sensors

### Software

- **agent/**: Implementation of AI agents with different personality types
- **database/**: Database connection and management utilities
- **emotionality/**: Emotional modeling for plant agents
- **plant_monitoring/**: Core monitoring system for sensor data processing
- **frontend/**: User interface components
- **helpers/**: Utility functions for various system components

## Getting Started

### Prerequisites

- Python 3.10+
- PlatformIO (for hardware development)
- Docker and Docker Compose

### Installation

1. Clone the repository:

    ```shell
    git clone https://github.com/vito913/Plant_software.git
    cd Plant_software
    ```

2. Install Python dependencies:

    ```shell
    cd Software
    pip install -r requirements.txt
    ```

3. Set up hardware using PlatformIO:

    ```shell
    cd ../Hardware/Plant_adapter
    platformio run
    ```

### Running the System

1. Start the software components:

    ```shell
    cd Software
    python main.py
    ```

2. Access the frontend application through the provided web interface.

## Features

- Real-time monitoring of plant environmental conditions
- AI-powered plant personalities that evolve based on conditions
- Chat interface for interacting with your plants
- Automated alerts for problematic conditions
- Historical data visualization
- Optional social features for plant interactions (premium feature)

## Documentation

See the `Documentation/` directory for detailed system documentation:

- [Application overview](Documentation/description_app.md)
- [LED signal reference](Documentation/led-signal-list.md)
- [Task timeline](Documentation/task_timeline.md)
- [System architecture diagrams](Documentation/System_sketch.drawio)
