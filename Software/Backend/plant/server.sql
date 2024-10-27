-- Create the database
CREATE DATABASE IF NOT EXISTS plant;
USE plant;

GRANT ALL PRIVILEGES ON plant.* TO 'Vito'@'%';
FLUSH PRIVILEGES;

CREATE TABLE IF NOT EXISTS plants (
    plant_id INT AUTO_INCREMENT PRIMARY KEY,
    plant_name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_plant_name (plant_name)
);

-- Insert the initial plant
INSERT INTO plants (plant_id, plant_name) VALUES (1, 'RoBERTa Thyme') ON DUPLICATE KEY UPDATE plant_name = plant_name;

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

-- Create the chat_history table
CREATE TABLE IF NOT EXISTS chat_history (
    chat_id INT AUTO_INCREMENT PRIMARY KEY,
    message_type ENUM('human', 'ai', 'system') NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    summary BOOLEAN DEFAULT FALSE,
    plant_id INT,
    processed BOOLEAN DEFAULT FALSE,
    emotionality JSON,
    FOREIGN KEY (plant_id) REFERENCES plants(plant_id),
    INDEX idx_plant_timestamp (plant_id, timestamp),
    INDEX idx_processed (processed)
);


-- Add the plant_emotionality table
CREATE TABLE IF NOT EXISTS plant_emotionality (
    plant_id INT PRIMARY KEY,
    emotionality JSON NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (plant_id) REFERENCES plants(plant_id)
);

CREATE TABLE IF NOT EXISTS chat_summary (
    plant_id INT PRIMARY KEY,
    summary TEXT,
    FOREIGN KEY (plant_id) REFERENCES plants(plant_id)
);

-- Add an index on the updated_at column for faster queries
CREATE INDEX idx_emotionality_updated_at ON plant_emotionality(updated_at);

-- Insert initial emotionality for the existing plant (RoBERTa Thyme)
INSERT INTO plant_emotionality (plant_id, emotionality)
VALUES (1, '{"pleasure": 0, "arousal": 0, "dominance": 0}')
ON DUPLICATE KEY UPDATE emotionality = emotionality;

-- Insert the sensor types associated with the plant
INSERT INTO sensor (sensor_type, plant_id) VALUES 
('light', 1),
('humidity', 1),
('temperature', 1),
('soil_moisture', 1),
('shock', 1)
ON DUPLICATE KEY UPDATE sensor_type = sensor_type;


-- Add the new sensor types for detailed light measurements
INSERT INTO sensor (sensor_type, plant_id) VALUES 
('light_red', 1),
('light_green', 1),
('light_blue', 1),
('light_clear', 1),
('color_temperature', 1)
ON DUPLICATE KEY UPDATE sensor_type = sensor_type;

-- Grant necessary privileges to the user
GRANT SELECT, INSERT, UPDATE, DELETE ON plant.plant_emotionality TO 'Vito'@'%';
FLUSH PRIVILEGES;
