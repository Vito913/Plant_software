import streamlit as st
import requests
import json
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set the API endpoint using the service name from docker-compose
API_ENDPOINT = "http://flask_api:5000/chat"

st.title("Chat with Your Plant")

# Initialize chat history
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "emotionality" in message:
            st.text(f"Plant's mood: {json.dumps(message['emotionality'], indent=2)}")

# Function to send message and update chat
def send_message(prompt):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Send the message to the API
    MAX_RETRIES = 3
    RETRY_DELAY = 2

    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"Sending request to API: {prompt}")
            response = requests.post(API_ENDPOINT, json={"message": prompt}, timeout=60)
            logger.info(f"Received response from API. Status code: {response.status_code}")
            logger.info(f"Response content: {response.text}")
            response.raise_for_status()
            response_data = response.json()
            logger.info(f"Parsed response data: {response_data}")
            
            plant_response = response_data.get("response")
            emotionality = response_data.get("emotionality", {})
            
            if plant_response:
                # Display assistant response in chat message container
                with st.chat_message("assistant"):
                    st.markdown(plant_response)
                    st.text(f"Plant's mood: {json.dumps(emotionality, indent=2)}")
                
                # Add assistant response to chat history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": plant_response,
                    "emotionality": emotionality
                })
            else:
                logger.error("No plant response in API response data")
                st.error("Failed to get a response from the plant. Please try again.")
            break
        except requests.RequestException as e:
            logger.error(f"Request failed: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                st.warning(f"Attempt {attempt + 1} failed. Retrying in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)
            else:
                st.error(f"Failed to get response from the plant after {MAX_RETRIES} attempts. Error: {str(e)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "I'm having trouble communicating right now. Please try again later."
                })

# Main chat input
if prompt := st.chat_input("What is your message?", key="main_chat_input"):
    send_message(prompt)

# Add some information about the plant
st.sidebar.title("About Your Plant")
st.sidebar.info("This is RoBERTa Thyme, your AI-powered plant companion. Feel free to chat and ask about its well-being!")

# Add example questions
st.sidebar.title("Example Questions")
example_questions = [
    "How are you feeling today?",
    "Do you need water?",
    "Is the temperature comfortable for you?",
]
for i, question in enumerate(example_questions):
    if st.sidebar.button(question, key=f"example_question_{i}"):
        send_message(question)