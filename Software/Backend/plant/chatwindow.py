import streamlit as st
import requests
import json
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Update the API endpoint to use the python_agent service name
API_ENDPOINT = "http://python_agent:5000/chat"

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
    
    try:
        logger.info(f"Sending request to API: {prompt}")
        response = requests.post(API_ENDPOINT, json={"message": prompt}, timeout=30)
        logger.info(f"Received response from API. Status code: {response.status_code}")
        logger.info(f"Response content: {response.text}")
        response.raise_for_status()
        response_data = response.json()
        logger.info(f"Parsed response data: {response_data}")
        
        if response_data.get("status") == "complete":
            plant_response = response_data.get("response")
            logger.info(f"Displaying plant response: {plant_response}")
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(plant_response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": plant_response,
            })
        elif response_data.get("status") == "processing":
            st.info("The plant is still thinking. Please wait a moment and try again.")
        else:
            logger.error("Unexpected response from API")
            st.error("Failed to get a response from the plant. Please try again.")
    except requests.RequestException as e:
        logger.error(f"Request failed: {str(e)}")
        st.error(f"Failed to get response from the plant. Error: {str(e)}")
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