#!/bin/bash

# Exit on error
set -e

echo "Setting up audio configuration for INMP441 and WM8960..."

# Install required packages
sudo apt-get update
sudo apt-get install -y python3-dev portaudio19-dev sox

# Copy audio configuration
sudo cp ../config/asound.conf /etc/asound.conf

# Add I2S configuration to config.txt if not present
if ! grep -q "dtparam=i2s=on" /boot/config.txt; then
    echo "dtparam=i2s=on" | sudo tee -a /boot/config.txt
fi

if ! grep -q "dtoverlay=i2s-mmap" /boot/config.txt; then
    echo "dtoverlay=i2s-mmap" | sudo tee -a /boot/config.txt
fi

if ! grep -q "dtoverlay=wm8960-soundcard" /boot/config.txt; then
    echo "dtoverlay=wm8960-soundcard" | sudo tee -a /boot/config.txt
fi

echo "Audio configuration completed. Please reboot your system."
