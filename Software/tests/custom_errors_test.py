import pytest
from src.errors import InitializationError, DatabaseError, MQTTError, ChromaError


def test_initialization_error():
    with pytest.raises(InitializationError) as exc_info:
        raise InitializationError("ComponentA", "Failed to initialize")
    assert (
        str(exc_info.value) == "InitializationError in ComponentA: Failed to initialize"
    )


def test_database_error():
    with pytest.raises(DatabaseError) as exc_info:
        raise DatabaseError("Connection failed", "DB1001", "SELECT * FROM users")
    assert (
        str(exc_info.value)
        == "DatabaseError: Connection failed\nError code: DB1001\nQuery: SELECT * FROM users"
    )

    with pytest.raises(DatabaseError) as exc_info:
        raise DatabaseError("Connection failed")
    assert str(exc_info.value) == "DatabaseError: Connection failed\n\n"


def test_mqtt_error():
    with pytest.raises(MQTTError) as exc_info:
        raise MQTTError("Failed to connect", "home/sensor")
    assert str(exc_info.value) == "MQTTError: Failed to connect\nTopic: home/sensor"

    with pytest.raises(MQTTError) as exc_info:
        raise MQTTError("Failed to connect")
    assert str(exc_info.value) == "MQTTError: Failed to connect\n"


def test_chroma_error():
    with pytest.raises(ChromaError) as exc_info:
        raise ChromaError("Chroma failure", {"detail": "Some detail"})
    assert (
        str(exc_info.value)
        == "ChromaError: Chroma failure\nDetails: {'detail': 'Some detail'}"
    )

    with pytest.raises(ChromaError) as exc_info:
        raise ChromaError("Chroma failure")
    assert str(exc_info.value) == "ChromaError: Chroma failure\n"
