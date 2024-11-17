import pytest
from errors import InitializationError, DatabaseError, MQTTError, ChromaError

def test_initialization_error():
    with pytest.raises(InitializationError) as exc_info:
        raise InitializationError("test_component", "test message")
    assert str(exc_info.value) == "InitializationError in test_component: test message"
    assert exc_info.value.component == "test_component"
    assert exc_info.value.message == "test message"


def test_database_error():
    # Test with all parameters
    with pytest.raises(DatabaseError) as exc_info:
        raise DatabaseError("db error", "ERR001", "SELECT * FROM table")
    assert "DatabaseError: db error" in str(exc_info.value)
    assert "Error code: ERR001" in str(exc_info.value)
    assert "Query: SELECT * FROM table" in str(exc_info.value)
    assert exc_info.value.error_code == "ERR001"
    assert exc_info.value.query == "SELECT * FROM table"

    # Test with minimal parameters
    with pytest.raises(DatabaseError) as exc_info:
        raise DatabaseError("db error")
    assert "DatabaseError: db error" in str(exc_info.value)
    assert exc_info.value.error_code is None
    assert exc_info.value.query is None


def test_mqtt_error():
    # Test with topic
    with pytest.raises(MQTTError) as exc_info:
        raise MQTTError("connection failed", "test/topic")
    assert "MQTTError: connection failed" in str(exc_info.value)
    assert "Topic: test/topic" in str(exc_info.value)
    assert exc_info.value.topic == "test/topic"

    # Test without topic
    with pytest.raises(MQTTError) as exc_info:
        raise MQTTError("connection failed")
    assert "MQTTError: connection failed" in str(exc_info.value)
    assert exc_info.value.topic is None


def test_chroma_error():
    # Test with details
    details = {"error_type": "connection", "code": 500}
    with pytest.raises(ChromaError) as exc_info:
        raise ChromaError("vector store error", details)
    assert "ChromaError: vector store error" in str(exc_info.value)
    assert "Details: " in str(exc_info.value)
    assert exc_info.value.details == details

    # Test without details
    with pytest.raises(ChromaError) as exc_info:
        raise ChromaError("vector store error")
    assert "ChromaError: vector store error" in str(exc_info.value)
    assert exc_info.value.details is None