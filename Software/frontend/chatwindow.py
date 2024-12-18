
"""Used to create a chat window for interacting with plants"""
import io
import logging
from typing import TypedDict

import pandas as pd
import requests
import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_ENDPOINT = "http://python_agent:5000/"

class PlantInfo(TypedDict):
    """Information about a plant"""
    agent_id: int
    plant_type: str
    agent_type: str
    capabilities: dict

def get_available_plants() -> list[PlantInfo]:
    """Fetch available plants from API"""
    try:
        response = requests.get(f"{API_ENDPOINT}plant/info", timeout=30)
        response.raise_for_status()
        plants: list[PlantInfo] = response.json().get("plants", [])
        return plants
    except requests.RequestException as e:
        logger.error("Failed to get plant info: %s", e)
        return []

def initialize_session_state() -> None:
    """Initialize session state for plant messages"""
    if "plant_messages" not in st.session_state:
        st.session_state.plant_messages = {}
    if "selected_agent_id" not in st.session_state:
        st.session_state.selected_agent_id = None

def send_message(prompt: str, agent_id: int) -> None:
    """Send message to specific plant"""
    if agent_id not in st.session_state.plant_messages:
        st.session_state.plant_messages[agent_id] = []

    st.session_state.plant_messages[agent_id].append({"role": "user", "content": prompt})

    try:
        response = requests.post(
            f"{API_ENDPOINT}chat",
            json={"agent_id": agent_id, "message": prompt},
            timeout=30
        )
        response.raise_for_status()
        response_data = response.json()
        if response_data.get("status") == "complete":
            plant_response = response_data.get("response", "")
            st.session_state.plant_messages[agent_id].append({"role": "assistant", "content": plant_response})
            return plant_response
    except requests.RequestException as e:
        logger.error("Failed to send message: %s", e)
        st.error(f"Failed to send message: {e}")

def download_chat_history(agent_id: int | None = None) -> str | None:
    """Download chat history for a specific plant"""
    try:
        if agent_id:
            response = requests.get(f"{API_ENDPOINT}chat/history?agent_id={agent_id}", timeout=60)
        else:
            response = requests.get(f"{API_ENDPOINT}chat/history", timeout=60)
        response.raise_for_status()
        data = response.json().get("data", [])

        logger.debug("Received data: %s", data[:2] if data else 'No data')

        if not data:
            logger.warning("No chat history data received")
            return None

        df = pd.DataFrame(data)
        logger.debug("DataFrame columns: %s", df.columns)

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
        logger.error("Request failed: %s", e)
        st.sidebar.error("Failed to download chat history. Please try again later.")
        return None
    except (pd.errors.EmptyDataError, ValueError, KeyError) as e:
        logger.error("Data processing error in download_chat_history: %s", e)
        st.sidebar.error(f"Error processing chat history: {e}")
        return None

def download_sensor_data(agent_id: int | None = None) -> str | None:
    """Used to download sensor data for a specific plant"""
    try:
        if agent_id:
            response = requests.get(f"{API_ENDPOINT}sensor/data?agent_id={agent_id}", timeout=60)
        else:
            response = requests.get(f"{API_ENDPOINT}sensor/data", timeout=60)
        response.raise_for_status()
        data = response.json()

        logger.info("Received sensor data with %d sensor types", len(data.get('sensor_data', {})))

        if not data.get('sensor_data'):
            logger.warning("No sensor data received")
            return None

        all_readings = []

        # Flatten the nested structure
        for sensor_type, readings in data['sensor_data'].items():
            for reading in readings:
                all_readings.append({
                    'sensor_type': sensor_type,
                    'value': reading['value'],
                    'timestamp': reading['timestamp'],
                    'comment': reading.get('comment', '')
                })

        # Create initial dataframe
        df = pd.DataFrame(all_readings)

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Pivot the dataframe to have sensor types as columns
        df_values = df.pivot(
            index='timestamp',
            columns='sensor_type',
            values='value'
        )

        # Pivot the comments and add '_comment' suffix to column names
        df_comments: pd.DataFrame = df.pivot(
            index='timestamp',
            columns='sensor_type',
            values='comment'
        ).add_suffix(suffix='_comment')

        # Combine the values and comments
        final_df: pd.DataFrame = pd.concat(objs=[df_values, df_comments], axis=1)

        # Reset index to make timestamp a column
        final_df.reset_index(inplace=True)

        # Sort by timestamp
        final_df = final_df.sort_values(by='timestamp')

        csv_buffer = io.StringIO()
        final_df.to_csv(path_or_buf=csv_buffer, index=False)
        return csv_buffer.getvalue()

    except requests.RequestException as e:
        logger.error("Request failed: %s", e)
        st.sidebar.error("Failed to download sensor data. Please try again later.")
        return None

def create_chat_interface(plant_info: PlantInfo) -> None:
    """Create chat interface for a specific plant"""
    agent_id = plant_info["agent_id"]
    plant_type = plant_info["plant_type"]

    st.header(f"Chat with {plant_type} (ID: {agent_id})")

    if agent_id not in st.session_state.plant_messages:
        st.session_state.plant_messages[agent_id] = []

    # Display chat history
    for msg in st.session_state.plant_messages[agent_id]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input(placeholder=f"Message to {plant_type}", key=f"chat_input_{agent_id}"):
        response = send_message(prompt, agent_id)
        if response != "Processing...":
            with st.chat_message("assistant"):
                st.markdown(response)

def main() -> None:
    """Used as the main function for displaying the streamlit app"""
    st.set_page_config(layout="wide")
    initialize_session_state()

    st.title("Plant Chat System")

    plants = get_available_plants()
    if not plants:
        st.error("No plants available or couldn't connect to server")
        return

    # Sidebar for agent selection and downloads
    st.sidebar.header("Available Agents")
    plant_names = [f"{p['plant_type']} (ID: {p['agent_id']})" for p in plants]
    selected_plant_name = st.sidebar.selectbox("Select Plant", plant_names)

    selected_plant_info = next(
        p for p in plants if f"{p['plant_type']} (ID: {p['agent_id']})" == selected_plant_name
    )
    st.session_state.selected_agent_id = selected_plant_info["agent_id"]

    # Download options
    st.sidebar.header("Download Data")
    if st.sidebar.button("Download Chat History"):
        csv_data = download_chat_history(selected_plant_info['agent_id'])
        if csv_data:
            st.sidebar.download_button(
                "Download Chat CSV",
                csv_data,
                file_name=f"chat_history_{selected_plant_info['agent_id']}.csv",
                mime="text/csv"
            )

    if st.sidebar.button("Download Sensor Data"):
        csv_data = download_sensor_data(selected_plant_info['agent_id'])
        if csv_data:
            st.sidebar.download_button(
                "Download Sensor CSV",
                csv_data,
                file_name=f"sensor_data_{selected_plant_info['agent_id']}.csv",
                mime="text/csv"
            )

    if st.sidebar.button("Download All Chat Histories"):
        csv_data = download_chat_history()
        if csv_data:
            st.sidebar.download_button(
                "Download All Chat CSV",
                csv_data,
                file_name="chat_history_all.csv",
                mime="text/csv"
            )

    if st.sidebar.button("Download All Sensor Data"):
        csv_data = download_sensor_data()
        if csv_data:
            st.sidebar.download_button(
                "Download All Sensor CSV",
                csv_data,
                file_name="sensor_data_all.csv",
                mime="text/csv"
            )

    # Main window: chat interface
    create_chat_interface(selected_plant_info)

if __name__ == "__main__":
    main()