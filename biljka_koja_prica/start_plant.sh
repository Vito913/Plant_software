#!/bin/bash

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate plant_env

# Change to project directory
cd ~/Plant_software/biljka_koja_prica

# Start the program
python __main__.py
