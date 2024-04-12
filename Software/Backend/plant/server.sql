-- Create the database
CREATE DATABASE IF NOT EXISTS plant;
USE plant;


-- CREATE TABLE IF NOT EXISTS user (
--     user_id INT AUTO_INCREMENT PRIMARY KEY,
--     username VARCHAR(255) NOT NULL,
--     password VARCHAR(255) NOT NULL,
--     email VARCHAR(255) NOT NULL,
-- );

CREATE TABLE IF NOT EXISTS plant (
    plant_id INT AUTO_INCREMENT PRIMARY KEY,
    -- user_id INT,
    plant_name VARCHAR(255) NOT NULL,
    -- FOREIGN KEY (user_id) REFERENCES user(user_id)
)

-- Create the sensor table
CREATE TABLE IF NOT EXISTS sensor (
    sensor_id INT AUTO_INCREMENT PRIMARY KEY,
    sensor_type VARCHAR(255) NOT NULL
    plant_id INT,
    FOREIGN KEY (plant_id) REFERENCES plant(plant_id)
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
    chat_id INT AUTO_INCREMENT PRIMARY KEY,
    message_type ENUM('human', 'ai') NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    plant_id INT,
    -- add emotions here
    FOREIGN KEY (plant_id) REFERENCES plant(plant_id)
);

CREATE TABLE IF NOT EXISTS message_queue (
    message_id INT AUTO_INCREMENT PRIMARY KEY,
    content TEXT NOT NULL,
    message_type ENUM('human', 'ai') NOT NULL,
    processed BOOLEAN DEFAULT FALSE,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    plant_id INT,
    FOREIGN KEY (plant_id) REFERENCES plant(plant_id)
);


-- Insert the sensor types
INSERT INTO sensor (sensor_type) VALUES ('light'), ('humidity'), ('temperature'), ('soil_moisture');