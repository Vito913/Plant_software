from dataclasses import dataclass, field
from datetime import datetime
from typing import Final, NotRequired, TypedDict


# Enhanced TypedDict definitions with NotRequired for optional fields
class ChatMessage(TypedDict):
    chat_id: int
    agent_id: int
    message_type: str
    content: str
    timestamp: datetime
    emotionality: float | None
    summary: NotRequired[str | None]
    interaction_time: NotRequired[float | None]
    pre_emotionality: NotRequired[float | None]
    tools_used: NotRequired[str | None]


class SensorInfo(TypedDict):
    sensor_id: int
    sensor_type: str
    value: float


class SensorResults(TypedDict):
    sensor_type: str
    value: float


class SensorTrend(TypedDict):
    sensor_type: str
    avg_value: float
    std_dev: float | None
    min_value: float
    max_value: float
    reading_count: int


class SensorReadings(TypedDict):
    """Dictionary mapping sensor types to their current values"""

    light: NotRequired[float]
    humidity: NotRequired[float]
    temperature: NotRequired[float]
    soil_moisture: NotRequired[float]
    shock: NotRequired[int]


class TableSchema(TypedDict):
    name: str
    required_columns: set[str]
    column_types: dict[str, str]


@dataclass
class SensorConfig:
    """Configuration for plant sensors with validation ranges."""

    types: list[str] = field(default_factory=list)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize default sensor types and their valid ranges."""
        if not self.types:
            self.types = [
                "light",
                "humidity",
                "temperature",
                "soil_moisture",
                "shock",
            ]

        if not self.ranges:
            self.ranges = {
                "light": (0, 1000),  # lux - adjusted for indoor plant values
                "humidity": (0, 100),  # percentage
                "temperature": (-20, 50),  # celsius
                "soil_moisture": (0, 100),  # percentage
                "shock": (0, 1),  # binary state (0 = no shock, 1 = shock detected)
            }

    def validate_sensor_type(self, sensor_type: str) -> bool:
        """Validate if a sensor type is supported."""
        return sensor_type in self.types


class DatabaseSchemaValidator:
    """Validates database schema and handles migrations."""

    SCHEMAS: Final[dict[str, TableSchema]] = {
        "plants": {
            "name": "plants",
            "required_columns": {"plant_id", "plant_name", "created_at", "updated_at"},
            "column_types": {
                "plant_id": "INT",
                "plant_name": "VARCHAR",
                "created_at": "TIMESTAMP",
                "updated_at": "TIMESTAMP",
            },
        },
        "sensor": {
            "name": "sensor",
            "required_columns": {"sensor_id", "sensor_type", "plant_id", "created_at"},
            "column_types": {
                "sensor_id": "INT",
                "sensor_type": "VARCHAR",
                "plant_id": "INT",
                "created_at": "TIMESTAMP",
            },
        },
        "reading": {
            "name": "reading",
            "required_columns": {"reading_id", "sensor_id", "value", "timestamp"},
            "column_types": {
                "reading_id": "INT",
                "sensor_id": "INT",
                "status": "VARCHAR",
                "comment": "VARCHAR",
                "value": "FLOAT",
                "timestamp": "TIMESTAMP",
            },
        },
    }

    def __init__(self, db):
        self.db = db

    def validate_schema(self) -> list[str]:
        """Validate database schema against expected structure.

        Returns:
            List of validation errors if any
        """
        errors = []

        for table_name, schema in self.SCHEMAS.items():
            # Check table existence
            result = self.db.execute_query(f"SHOW TABLES LIKE '{table_name}'", params=())
            if not result:
                errors.append(f"Missing required table: {table_name}")
                continue

            # Check columns
            columns_result = self.db.execute_query(f"SHOW COLUMNS FROM {table_name}", params=())
            if not columns_result:
                errors.append(f"Could not retrieve columns for table: {table_name}")
                continue

            existing_columns = {col["Field"] for col in columns_result}
            missing_columns = schema["required_columns"] - existing_columns

            if missing_columns:
                errors.append(f"Table {table_name} missing required columns: {missing_columns}")

            # Validate column types
            for col in columns_result:
                expected_type = schema["column_types"].get(col["Field"])
                if expected_type and not col["Type"].upper().startswith(expected_type):
                    errors.append(f"Column {table_name}.{col['Field']} has incorrect type: " f"expected {expected_type}, got {col['Type']}")

        return errors
