-- Create the database
CREATE DATABASE IF NOT EXISTS plant;
USE plant;


-- Create the sensor table
CREATE TABLE IF NOT EXISTS sensor (
    sensor_id INT AUTO_INCREMENT PRIMARY KEY,
    sensor_type VARCHAR(255) NOT NULL
);

-- Create the reading table
CREATE TABLE IF NOT EXISTS reading (
    reading_id INT AUTO_INCREMENT PRIMARY KEY,
    sensor_id INT,
    comment VARCHAR(255),
    value FLOAT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sensor_id) REFERENCES sensor(sensor_id)
);

-- Create the chat_history table
CREATE TABLE IF NOT EXISTS chat_history (
    message_id INT AUTO_INCREMENT PRIMARY KEY,
    message_type ENUM('human', 'ai') NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    -- add emotions here
);

-- Insert the sensor types
INSERT INTO sensor (sensor_type) VALUES ('light'), ('humidity'), ('temperature'), ('soil_moisture');