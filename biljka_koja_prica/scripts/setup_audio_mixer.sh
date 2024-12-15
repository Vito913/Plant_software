#!/bin/bash

# Wait for sound card to be ready
sleep 2

# Set capture (microphone) settings
amixer -c 1 sset 'Capture' 100%
amixer -c 1 sset 'Left Input Boost Mixer LINPUT1' 100%
amixer -c 1 sset 'Right Input Boost Mixer RINPUT1' 100%

# Set playback (speaker) settings
amixer -c 1 sset 'Speaker' 90%
amixer -c 1 sset 'Headphone' 90%

# Enable PCM path for output
amixer -c 1 sset 'Left Output Mixer PCM' on
amixer -c 1 sset 'Right Output Mixer PCM' on

# Disable monitoring paths to prevent feedback
amixer -c 1 sset 'Left Output Mixer Boost Bypass' off
amixer -c 1 sset 'Right Output Mixer Boost Bypass' off

echo "Audio mixer settings applied successfully!"
