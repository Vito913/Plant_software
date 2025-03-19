import pytest

from src.errors import ChromaError, DatabaseError, InitializationError, MQTTError


def test_initialization_error():
    with pytest.raises(expected_exception=InitializationError) as exc_info:
        raise InitializationError(component="ComponentA", message="Failed to initialize")
    assert str(exc_info.value) == "InitializationError in ComponentA: Failed to initialize"


def test_database_error():
    with pytest.raises(expected_exception=DatabaseError) as exc_info:
        raise DatabaseError(message="Connection failed", error_code="DB1001", query="SELECT * FROM users")
    assert str(exc_info.value) == "DatabaseError: Connection failed\nError code: DB1001\nQuery: SELECT * FROM users"

    with pytest.raises(expected_exception=DatabaseError) as exc_info:
        raise DatabaseError(message="Connection failed")
    assert str(exc_info.value) == "DatabaseError: Connection failed\n\n"


def test_mqtt_error():
    with pytest.raises(expected_exception=MQTTError) as exc_info:
        raise MQTTError(message="Failed to connect", topic="home/sensor")
    assert str(exc_info.value) == "MQTTError: Failed to connect\nTopic: home/sensor"

    with pytest.raises(expected_exception=MQTTError) as exc_info:
        raise MQTTError(message="Failed to connect")
    assert str(exc_info.value) == "MQTTError: Failed to connect\n"


def test_chroma_error():
    with pytest.raises(expected_exception=ChromaError) as exc_info:
        raise ChromaError(message="Chroma failure", details={"detail": "Some detail"})
    assert str(exc_info.value) == "ChromaError: Chroma failure\nDetails: {'detail': 'Some detail'}"

    with pytest.raises(expected_exception=ChromaError) as exc_info:
        raise ChromaError(message="Chroma failure")
    assert str(exc_info.value) == "ChromaError: Chroma failure\n"
