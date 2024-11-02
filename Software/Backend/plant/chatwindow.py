import io
import streamlit as st
import requests


import logging
import pandas as pd
from typing import TypedDict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Update the API endpoint to use the python_agent service name
API_ENDPOINT = "http://python_agent:5000/"

class PlantInfo(TypedDict):
    plant_id: int
    plant_type: str
    agent_type: str
    capabilities: dict

def get_available_plants() -> list[PlantInfo]:
    """Fetch available plants from API"""
    try:
        response = requests.get(f"{API_ENDPOINT}plant/info", timeout=30)
        response.raise_for_status()
        return response.json().get("plants", [])
    except Exception as e:
        logger.error(f"Failed to get plant info: {e}")
        return []

# Initialize session state
if "plant_messages" not in st.session_state:
    st.session_state.plant_messages = {}

def send_message(prompt: str, plant_id: int) -> None:
    """Send message to specific plant"""
    if plant_id not in st.session_state.plant_messages:
        st.session_state.plant_messages[plant_id] = []
        
    # Add user message
    st.session_state.plant_messages[plant_id].append({"role": "user", "content": prompt})

    response = requests.post(
        f"{API_ENDPOINT}chat",
        json={
            "plant_id": plant_id,
            "message": {"flag": ["chat"], "message": prompt}
        },
        timeout=30
    )
    response.raise_for_status()
    response_data = response.json()
    if response_data.get("status") == "complete":
        plant_response = response_data.get("response", "")
        st.session_state.plant_messages[plant_id].append({
            "role": "assistant",
            "content": plant_response
        })
        return plant_response

def create_chat_interface(plant_info: PlantInfo):
    """Create chat interface for a specific plant"""
    plant_id = plant_info["plant_id"]
    
    st.subheader(f"Chat with {plant_info['plant_type']} (ID: {plant_id})")
    
    # Show capabilities
    with st.expander("Plant Details"):
        st.json(plant_info["capabilities"])
    
    # Chat history for this plant
    if plant_id not in st.session_state.plant_messages:
        st.session_state.plant_messages[plant_id] = []
        
    # Display chat history
    for msg in st.session_state.plant_messages[plant_id]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # Chat input
    if prompt := st.chat_input(f"Message to {plant_info['plant_type']}", key=f"chat_input_{plant_id}"):
        response = send_message(prompt, plant_id)
        if response != "Processing...":
            with st.chat_message("assistant"):
                st.markdown(response)

def main():
    st.title("Plant Chat System")
    
    # Fetch available plants
    plants = get_available_plants()
    if not plants:
        st.error("No plants available or couldn't connect to server")
        return
        
    # Create tabs for different plants
    tabs = st.tabs([f"{p['plant_type']} ({p['agent_type']})" for p in plants])
    
    # Create chat interface for each plant
    for tab, plant_info in zip(tabs, plants):
        with tab:
            create_chat_interface(plant_info)
            
            # Add download buttons
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Download Chat History", key=f"download_chat_{plant_info['plant_id']}"):
                    csv_data = download_chat_history(plant_info['plant_id'])
                    if csv_data:
                        st.download_button(
                            "Download Chat CSV",
                            csv_data,
                            file_name=f"chat_history_{plant_info['plant_id']}.csv",
                            mime="text/csv",
                        )
            with col2:
                if st.button("Download Sensor Data", key=f"download_sensor_{plant_info['plant_id']}"):
                    csv_data = download_sensor_data(plant_info['plant_id'])
                    if csv_data:
                        st.download_button(
                            "Download Sensor CSV",
                            csv_data,
                            file_name=f"sensor_data_{plant_info['plant_id']}.csv",
                            mime="text/csv",
                        )

# Update download functions
def download_chat_history(plant_id: int):
    try:
        response = requests.get(f"{API_ENDPOINT}chat/history?plant_id={plant_id}", timeout=60)
        response.raise_for_status()
        data = response.json().get("data", [])
        
        logger.debug(f"Received data: {data[:2] if data else 'No data'}")  # Log first two entries or 'No data' if empty
        
        if data == []:
            logger.warning("No chat history data received")

        
        df = pd.DataFrame(data)
        logger.debug(f"DataFrame columns: {df.columns}")
        
        if 'timestamp' not in df.columns:
            logger.error("'timestamp' column not found in the data")

        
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

    except Exception as e:
        logger.error(f"Unexpected error in download_chat_history: {str(e)}")
        st.sidebar.error(f"An unexpected error occurred: {str(e)}")

def download_sensor_data(plant_id: int):
    try:
        response = requests.get(f"{API_ENDPOINT}sensor/data?plant_id={plant_id}", timeout=60)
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

if __name__ == "__main__":
    main()
