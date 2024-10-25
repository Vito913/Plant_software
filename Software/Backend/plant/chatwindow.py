import io
import streamlit as st
import requests
import json
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Update the API endpoint to use the python_agent service name
API_ENDPOINT = "http://python_agent:5000/"

st.title("Chat with Your Plant")

# Initialize chat history
if "messages" not in st.session_state:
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
        response = requests.post(
            API_ENDPOINT + "chat", json={"message": prompt}, timeout=30
        )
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
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": plant_response,
                }
            )
        elif response_data.get("status") == "processing":
            st.info("The plant is still thinking. Please wait a moment and try again.")
        else:
            logger.error("Unexpected response from API")
            st.error("Failed to get a response from the plant. Please try again.")
    except requests.RequestException as e:
        logger.error(f"Request failed: {str(e)}")
        st.error(f"Failed to get response from the plant. Error: {str(e)}")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "I'm having trouble communicating right now. Please try again later.",
            }
        )

def download_chat_history():
    
    try:
        response = requests.get(API_ENDPOINT + "get_chat", timeout=60)
        response.raise_for_status()
        data = response.json().get("data", [])
        
        logger.info(f"Received data: {data[:2] if data else 'No data'}")  # Log first two entries or 'No data' if empty
        
        if data == []:
            logger.warning("No chat history data received")
            return None
        
        df = pd.DataFrame(data)
        logger.info(f"DataFrame columns: {df.columns}")
        
        if 'timestamp' not in df.columns:
            logger.error("'timestamp' column not found in the data")
            return None
        
        # Convert timestamp to datetime object
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
        
        # Sort values
        df = df.sort_values("timestamp")
        
        # Check for any NaT values after conversion
        if df['timestamp'].isna().any():
            logger.warning("Some timestamp values could not be parsed")
        
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        return csv_data
        
    except requests.RequestException as e:
        logger.error(f"Request failed: {str(e)}")
        st.sidebar.error("Failed to download chat history. Please try again later.")
        return None
    except Exception as e:
        logger.error(f"Unexpected error in download_chat_history: {str(e)}")
        st.sidebar.error(f"An unexpected error occurred: {str(e)}")
        return None


def download_sensor_data():
    try:
        response = requests.get(API_ENDPOINT + "get_sensor_data", timeout=60)
        response.raise_for_status()
        data = response.json()
        
        logger.info(f"Received sensor data with {len(data.get('sensor_data', {}))} sensor types")
        
        if not data.get('sensor_data'):
            logger.warning("No sensor data received")
            return None
            
        # Create a list to store all readings
        all_readings = []
        
        # Flatten the nested structure
        for sensor_type, readings in data['sensor_data'].items():
            for reading in readings:
                all_readings.append({
                    'sensor_type': sensor_type,
                    'value': reading['value'],
                    'timestamp': reading['timestamp'],
                    'comment': reading.get('comment', '')  # Use get() with default empty string
                })
        
        # Create initial dataframe
        df = pd.DataFrame(all_readings)
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Pivot the dataframe to have sensor types as columns
        # First pivot the values
        df_values = df.pivot(
            index='timestamp',
            columns='sensor_type',
            values='value'
        )
        
        # Then pivot the comments and add '_comment' suffix to column names
        df_comments = df.pivot(
            index='timestamp',
            columns='sensor_type',
            values='comment'
        ).add_suffix('_comment')
        
        # Combine the values and comments
        final_df = pd.concat([df_values, df_comments], axis=1)
        
        # Reset index to make timestamp a column
        final_df.reset_index(inplace=True)
        
        # Sort by timestamp
        final_df = final_df.sort_values('timestamp')
        
        csv_buffer = io.StringIO()
        final_df.to_csv(csv_buffer, index=False)
        return csv_buffer.getvalue()
        
    except requests.RequestException as e:
        logger.error(f"Request failed: {str(e)}")
        st.sidebar.error("Failed to download sensor data. Please try again later.")
        return None
    except Exception as e:
        logger.error(f"Unexpected error in download_sensor_data: {str(e)}")
        st.sidebar.error(f"An unexpected error occurred: {str(e)}")
        return None

# Main chat input
if prompt := st.chat_input("What is your message?", key="main_chat_input"):
    send_message(prompt)

# Add some information about the plant
st.sidebar.title("About Your Plant")
st.sidebar.info(
    "This is RoBERTa Thyme, your AI-powered plant companion. Feel free to chat and ask about its well-being!"
)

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

st.sidebar.title("Download Chat History")
if st.sidebar.button("Download Chat History"):
    csv_data = download_chat_history()
    if csv_data is not None:
        st.sidebar.download_button(
            label="Download Chat History CSV",
            data=csv_data,
            file_name="chat_history.csv",
            mime="text/csv",
        )
    else:
        st.sidebar.error("Failed to prepare chat history. Please try again.")

# Add Download Sensor Data button below the Chat History button
st.sidebar.title("Download Sensor Data")
if st.sidebar.button("Download Sensor Data"):
    csv_data = download_sensor_data()
    if csv_data is not None:
        st.sidebar.download_button(
            label="Download Sensor Data CSV",
            data=csv_data,
            file_name="sensor_data.csv",
            mime="text/csv",
        )
    else:
        st.sidebar.error("Failed to prepare sensor data. Please try again.")
