-- Create the database
CREATE DATABASE IF NOT EXISTS plant;
USE plant;
-- Add these lines at the beginning of your server.sql
CREATE USER IF NOT EXISTS 'Vito' @'%' IDENTIFIED BY 'Ayylmao69!';
GRANT ALL PRIVILEGES ON *.* TO 'Vito' @'%';
FLUSH PRIVILEGES;
-- Create the plants table
CREATE TABLE IF NOT EXISTS plants (
    plant_id INT AUTO_INCREMENT PRIMARY KEY,
    plant_name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_plant_name (plant_name)
) AUTO_INCREMENT = 1;
-- Create the sensor table
CREATE TABLE IF NOT EXISTS sensor (
    sensor_id INT AUTO_INCREMENT PRIMARY KEY,
    sensor_type VARCHAR(255) NOT NULL,
    plant_id INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (plant_id) REFERENCES plants(plant_id),
    UNIQUE INDEX idx_sensor_type (sensor_type, plant_id)
);
-- Create the reading table
CREATE TABLE IF NOT EXISTS reading (
    reading_id INT AUTO_INCREMENT PRIMARY KEY,
    sensor_id INT,
    status VARCHAR(50),
    comment VARCHAR(255),
    value FLOAT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sensor_id) REFERENCES sensor(sensor_id),
    INDEX idx_sensor_timestamp (sensor_id, timestamp)
);
-- Create the chat_history table with default plant_id set to 1
CREATE TABLE IF NOT EXISTS chat_history (
    chat_id INT AUTO_INCREMENT PRIMARY KEY,
    message_type ENUM('human', 'ai', 'system') NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    agent_id INT NOT NULL,
    plant_id INT DEFAULT 1,
    summary BOOLEAN DEFAULT FALSE,
    interaction_time FLOAT,
    emotionality JSON,
    pre_emotionality JSON,
    tools_used VARCHAR(255),
    FOREIGN KEY (plant_id) REFERENCES plants(plant_id),
    INDEX idx_plant_timestamp (plant_id, timestamp)
);