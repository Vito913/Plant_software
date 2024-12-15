# Talking Plant Project

This project allows a Raspberry Pi to interact with a user via voice input and output. It uses OpenAI's Whisper for speech recognition and GPT-based models for generating responses, simulating a sentient plant's interaction.

## Hardware Requirements

- **Raspberry Pi**
- **WM8960 Audio HAT**: [WM8960 Audio HAT](https://www.waveshare.com/wiki/WM8960_Audio_HAT)
- **Microphone and Speaker** connected via the Audio HAT or any other way
- **Push Button** connected to GPIO pin 14 - This can be changed in main.py

## Setup Instructions

### 1. Get all the files onto the pi

this can be done by cloning the repository
You may need to authenticate yourself with your github account using gh cli auth login

```sh
git clone 

```

### 2. Set Up API Keys

Create a .secrets directory and add your OpenAI and LangSmith API keys:

```sh
mkdir .secrets
echo "your_openai_api_key" > .secrets/key
echo "your_langsmith_api_key" > .secrets/key2
```

### 3. Install Docker and Docker Compose

Make sure Docker and Docker Compose are installed on your Raspberry Pi.

- [Install Docker](https://docs.docker.com/engine/install/debian/)
- [Install Docker Compose](https://docs.docker.com/compose/install/)

### 4. Install WM8960 Audio HAT Drivers

Follow the instructions on the [WM8960 Audio HAT Wiki](https://www.waveshare.com/wiki/WM8960_Audio_HAT#Method_1._Raspberry_Pi_OS) to install the necessary drivers.

### 5. Run Docker-Compose

Run the following command to build and start the Docker container:

```sh
docker-compose up --build
```

### 6. Fix Any errors that may occur

This is currently an unstable build and may not work. if you find an error try and fix it.

### 7. Interact with the Plant

- **Recording**: Press and hold the button connected to GPIO pin 14 to record your message.
- **Transcription**: The system uses OpenAI's Whisper model to transcribe your speech.
- **Response**: The plant agent processes your input and generates a response.
- **Playback**: The response is converted to speech and played through the speaker.

### 8. Things i think need to be done to make this work

- [ ] **Fix the Dockerfile**: Check if dockerfile has everything needed to run the application
- [ ] **Fix the requirements.txt**: Check if all the dependencies are listed in the requirements.txt file
- [ ] **Fix the microphone code**: This is done in `main.py` and `talkers_and_listeners.py` we dont know how the microphone is connected to the pi
- [ ] **Remake audio output code**: This is done in `main.py` and `talkers_and_listeners.py` we don't know if the pi will pay audio through the audio hat

## Project Structure

- `__main__.py` : The main entry point of the application.
- `agent.py` : Contains the `PlantAgent` class defining the plant's behavior.
- `emodel.py` : Implements the emotional model for the agent.
- `agent_interaction.py` : Manages the environment and agent interactions.
- `talkers_and_listeners.py` : Handles audio recording, transcription, TTS, and playback.
- `requirements.txt` : Lists all Python dependencies.
- `Dockerfile` : Dockerfile to build the application image.
- `docker-compose.yml` : Configuration to run services with Docker Compose.

## Troubleshooting

- **Audio Issues**: Verify the WM8960 Audio HAT drivers are correctly installed.
- **Button Not Detected**: Ensure the button is connected to the correct GPIO pin (default is 14).
- **API Keys**: Confirm that your API keys are correctly set in the .secrets directory.
- **Docker Errors**: Ensure Docker and Docker Compose are properly installed and configured.
