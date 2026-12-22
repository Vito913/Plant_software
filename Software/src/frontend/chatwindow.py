"""Streamlit frontend for plant monitoring and interaction system."""

import datetime
import io
import logging
from typing import Final, TypedDict, cast

import pandas as pd
import requests
import streamlit as st

API_ENDPOINT: Final[str] = "http://python_agent:5000/"

logger = logging.getLogger(__name__)


class PlantInfo(TypedDict):
    """Information about a plant agent instance.

    Attributes:
        agent_id: Unique identifier for the agent
        plant_type: The type/species of the plant
        agent_type: The type of agent implementation used
    """

    agent_id: int
    plant_type: str
    agent_type: str


@st.cache_data
def _fetch_available_plants() -> list[PlantInfo]:
    """Fetch available plants from API.

    Returns:
        List of plant information dictionaries
    """
    try:
        response = requests.get(f"{API_ENDPOINT}plant/info", timeout=30)
        response.raise_for_status()
        data = response.json()

        # Handle both list and dictionary responses for better robustness
        if isinstance(data, dict):
            if "error" in data:
                logger.error("API returned an error: %s", data["error"])
                return []
            logger.warning("API returned single plant as dict, converting to list")
            data = [data]
        elif not isinstance(data, list):
            logger.error("Expected list or dict of plants, got %s", type(data))
            return []

        # Validate each plant entry
        valid_plants = []
        for plant in data:
            if isinstance(plant, dict) and all(key in plant for key in ["agent_id", "plant_type", "agent_type"]):
                valid_plants.append(cast("PlantInfo", plant))
            else:
                logger.warning("Invalid plant entry: %s", plant)

        if not valid_plants:
            logger.warning("No valid plants found in API response")
            return []

    except requests.RequestException:
        logger.exception("Failed to get plant info")
        st.error("Could not connect to plant system. Please try again later.")
        return []
    except (ValueError, KeyError):
        logger.exception("Invalid data received from API")
        st.error("Received invalid data from plant system")
        return []
    else:
        return valid_plants


class PlantChatUI:
    """Manages the plant chat interface and related UI components."""

    def __init__(self) -> None:
        """Initialize the Plant Chat UI components."""
        if "plant_messages" not in st.session_state:
            st.session_state.plant_messages = {}
        if "selected_agent_id" not in st.session_state:
            st.session_state.selected_agent_id = None

    @staticmethod
    def get_available_plants() -> list[PlantInfo]:
        """Get the available plants, asking the API again as long as it returns none.

        Returns:
            List of plant information dictionaries
        """
        plants = _fetch_available_plants()
        if not plants:
            _fetch_available_plants.clear()
        return plants

    def send_message(self, prompt: str, agent_id: int) -> str | None:
        """Send message to specific plant and handle response.

        Args:
            prompt: The message to send
            agent_id: The ID of the target plant agent
        Returns:
            Optional string containing the agent's response
        """
        if agent_id not in st.session_state.plant_messages:
            st.session_state.plant_messages[agent_id] = []

        # Add user message to history
        st.session_state.plant_messages[agent_id].append({"role": "user", "content": prompt})

        with st.spinner("Generating Response..."):
            try:
                response = requests.post(
                    f"{API_ENDPOINT}chat",
                    json={"agent_id": agent_id, "message": prompt},
                    timeout=120,
                )
                response.raise_for_status()
                response_data = response.json()

                if not response_data or not response_data.get("response"):
                    logger.warning("No response data in API response")
                    st.error("Received empty response from plant")
                    return None

                # Extract the response content string
                plant_response = response_data["response"]

                if isinstance(plant_response, dict):
                    plant_response = str(plant_response)

                st.session_state.plant_messages[agent_id].append({"role": "assistant", "content": plant_response})

            except requests.exceptions.Timeout:
                logger.exception("Request timed out")
                st.error("The server took too long to respond. The plant's thinking might be taking longer than usual.")
                return None
            except requests.RequestException as e:
                logger.exception("Failed to send message")
                st.error(f"Failed to send message: {e}")
                return None
            else:
                return plant_response

    def download_chat_history(self) -> str | None:
        """Download chat history for the current plant.

        Returns:
            Optional CSV string containing chat history
        """
        if not st.session_state.selected_agent_id:
            st.error("No plant selected")
            return None

        try:
            response = requests.get(
                f"{API_ENDPOINT}chat/history",
                params={"agent_id": st.session_state.selected_agent_id},
                timeout=160,
            )
            response.raise_for_status()
            data = response.json().get("data", [])

            if not data:
                logger.warning("No chat history data received")
                st.sidebar.warning("No chat history available")
                return None

            # Process and flatten complex structures for CSV export
            processed_data = []
            for entry in data:
                processed_entry = entry.copy()

                # Handle emotionality - could be dict, float or None
                if isinstance(entry.get("emotionality"), dict):
                    # Extract PAD values
                    for key, value in entry["emotionality"].items():
                        processed_entry[f"emotionality_{key}"] = value
                    processed_entry.pop("emotionality", None)  # Remove the original dict

                # Handle pre_emotionality similarly
                if isinstance(entry.get("pre_emotionality"), dict):
                    for key, value in entry["pre_emotionality"].items():
                        processed_entry[f"pre_emotionality_{key}"] = value
                    processed_entry.pop("pre_emotionality", None)

                processed_data.append(processed_entry)

            # Create DataFrame and handle timestamps
            chat_data = pd.DataFrame(processed_data)

            # Convert timestamps
            if "timestamp" in chat_data.columns:
                chat_data["timestamp"] = pd.to_datetime(chat_data["timestamp"], errors="coerce")
                chat_data = chat_data.sort_values("timestamp")

                if chat_data["timestamp"].isna().any():
                    logger.warning("Some timestamp values could not be parsed")

            csv_buffer = io.StringIO()
            chat_data.to_csv(csv_buffer, index=False)
            return csv_buffer.getvalue()

        except requests.RequestException:
            logger.exception("Request failed:")
            st.sidebar.error("Failed to download chat history. Please try again later.")
            return None
        except (pd.errors.EmptyDataError, ValueError, KeyError):
            logger.exception("Data processing error in download_chat_history:")
            st.sidebar.error("Error processing chat history")
            return None
        except Exception as e:
            logger.exception("Unexpected error in download_chat_history")
            st.sidebar.error(f"Unexpected error: {e!s}")
            return None

    def download_sensor_data(self) -> str | None:
        """Download sensor data for the current plant.

        Returns:
            Optional CSV string containing sensor readings
        """
        if not st.session_state.selected_agent_id:
            st.error("No plant selected")
            return None

        try:
            response = requests.get(
                f"{API_ENDPOINT}sensor/data",
                params={"agent_id": st.session_state.selected_agent_id},
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()

            logger.info("Received sensor data response: %s", data)

            if not data:
                logger.warning("Empty data received from sensor endpoint")
                st.sidebar.warning("No sensor data available for this plant")
                return None

            if "data" not in data:
                logger.warning("Missing 'data' key in response. Keys found: %s", data.keys())
                st.sidebar.warning("Sensor data format invalid - missing expected data")
                return None

            if not data.get("data"):
                logger.warning("Empty data received")
                st.sidebar.warning("No sensor readings available for this plant")
                return None

            # Handle data as a list (as returned by the API)
            sensor_readings = data.get("data", [])
            if not sensor_readings:
                logger.warning("No sensor readings found")
                st.sidebar.warning("No sensor readings found")
                return None

            # Convert the list directly to a DataFrame
            sensor_dataframe = pd.DataFrame(sensor_readings)

            # Verify required columns exist
            required_columns = ["sensor_type", "value", "timestamp"]
            if not all(col in sensor_dataframe.columns for col in required_columns):
                missing = [col for col in required_columns if col not in sensor_dataframe.columns]
                logger.warning("Missing required columns in sensor data: %s", missing)
                st.sidebar.warning(f"Sensor data is missing required fields: {', '.join(missing)}")
                return None

            # Add comment column if not present
            if "comment" not in sensor_dataframe.columns:
                sensor_dataframe["comment"] = ""

            # Convert timestamp
            sensor_dataframe["timestamp"] = pd.to_datetime(sensor_dataframe["timestamp"])

            # Create pivoted dataframes for values and comments
            try:
                # Pivot the data for better CSV presentation
                df_values = sensor_dataframe.pivot_table(
                    index="timestamp",
                    columns="sensor_type",
                    values="value",
                    aggfunc="first",
                )

                df_comments = sensor_dataframe.pivot_table(
                    index="timestamp",
                    columns="sensor_type",
                    values="comment",
                    aggfunc="first",
                ).add_suffix("_comment")

                # Combine and format final dataframe
                final_df = pd.concat([df_values, df_comments], axis=1)
                final_df = final_df.reset_index()  # Fix: properly reset index
                final_df = final_df.sort_values(by="timestamp")

                csv_buffer = io.StringIO()
                final_df.to_csv(csv_buffer, index=False)
                return csv_buffer.getvalue()

            except Exception as e:
                logger.exception("Error pivoting sensor data")
                st.sidebar.error(f"Error formatting sensor data: {e}")

                csv_buffer = io.StringIO()
                sensor_dataframe.to_csv(csv_buffer, index=False)
                return csv_buffer.getvalue()

        except requests.RequestException:
            logger.exception("Request failed")
            st.sidebar.error("Failed to download sensor data. Please try again later.")
            return None
        except Exception as e:
            msg = f"Error processing sensor data: {e}"
            logger.exception(msg)
            st.sidebar.error(msg)
            return None

    def create_chat_interface(self, plant_info: PlantInfo) -> None:
        """Create chat interface for a specific plant.

        Args:
            plant_info: Dictionary containing plant information
        """
        agent_id = plant_info["agent_id"]
        plant_type = plant_info["plant_type"]
        agent_type = plant_info["agent_type"]

        # Chat interface header
        st.header(f"Chat with {plant_type}")
        st.subheader(f"Agent Type: {agent_type} (ID: {agent_id})")
        st.divider()

        # Initialize chat history for this plant
        if agent_id not in st.session_state.plant_messages:
            st.session_state.plant_messages[agent_id] = []

        # Display chat history
        for msg in st.session_state.plant_messages[agent_id]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        if prompt := st.chat_input(placeholder=f"Message to {plant_type}", key=f"chat_input_{agent_id}"):
            # Display user message immediately (even though it's already in history, this helps with UI refresh)
            with st.chat_message("user"):
                st.markdown(prompt)

            # Send message and get response
            response = self.send_message(prompt, agent_id)

            # Display response if successful
            if response:
                with st.chat_message("assistant"):
                    st.markdown(response)

    def setup_sidebar(self) -> PlantInfo | None:
        """Set up the sidebar with plant selection and download options.

        Returns:
            Optional selected plant information
        """
        st.sidebar.header("Available Agents")
        plants = self.get_available_plants()

        if not plants:
            st.error("No plants available")
            return None

        try:
            # Create a safe display name for each plant
            plant_names = []
            plant_map = {}
            for plant in plants:
                display_name = f"{plant.get('plant_type', 'Unknown')} (ID: {plant.get('agent_id', 'N/A')})"
                plant_names.append(display_name)
                plant_map[display_name] = plant

            if not plant_names:
                st.error("No valid plants available")
                return None

            selected_plant_name = st.sidebar.selectbox("Select Plant", plant_names)
            selected_plant_info = plant_map[selected_plant_name]
            st.session_state.selected_agent_id = selected_plant_info["agent_id"]

        except (KeyError, ValueError):
            logger.exception("Error processing plant data")
            st.error("Error processing plant data")
            return None

        # Download options
        st.sidebar.header("Download Data")
        with st.sidebar.expander("Download Options"):
            if st.button("Download Chat History") and (csv_data := self.download_chat_history()):
                st.download_button(
                    "Download Chat CSV",
                    csv_data,
                    file_name=f"chat_history_{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1)))}.csv",
                    mime="text/csv",
                )

            if st.button("Download Sensor Data") and (csv_data := self.download_sensor_data()):
                st.download_button(
                    "Download Sensor CSV",
                    csv_data,
                    file_name=f"sensor_data_{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1)))}.csv",
                    mime="text/csv",
                )

        return selected_plant_info


def main() -> None:
    """Main entry point for the Streamlit application."""
    st.set_page_config(page_title="Plant Chat System", page_icon="🌱", layout="wide")

    st.title("Plant Chat System")

    ui = PlantChatUI()
    if selected_plant := ui.setup_sidebar():
        ui.create_chat_interface(selected_plant)


if __name__ == "__main__":
    main()
