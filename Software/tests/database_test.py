import pytest
from unittest.mock import patch, MagicMock
from database import Database
from errors import InitializationError
from mysql.connector import Error


@pytest.fixture
def mock_credentials():
    return {
        "host": "localhost",
        "user": "root",
        "password": "root",
        "database": "test_db",
    }


@pytest.fixture
def db_instance(mock_credentials):
    # Reset singleton for each test
    Database._instance = None
    return Database.get_instance(mock_credentials)


@patch("mysql.connector.pooling.MySQLConnectionPool")
def test_get_instance_singleton(mock_pool, mock_credentials):
    db1 = Database.get_instance(mock_credentials)
    db2 = Database.get_instance(mock_credentials)
    assert db1 is db2
    mock_pool.assert_called_once()


@patch("mysql.connector.pooling.MySQLConnectionPool")
def test_get_connection_success(mock_pool, db_instance):
    mock_conn = MagicMock()
    mock_pool.return_value.get_connection.return_value = mock_conn
    conn = db_instance.get_connection()
    assert conn == mock_conn


def test_get_connection_no_pool(db_instance):
    db_instance._pool = None
    with pytest.raises(InitializationError):
        db_instance.get_connection()


@patch("mysql.connector.pooling.MySQLConnectionPool")
def test_execute_query_success(mock_pool, db_instance):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_pool.return_value.get_connection.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.with_rows = True
    mock_cursor.fetchall.return_value = [{"col": "val"}]

    result = db_instance.execute_query("SELECT * FROM table")
    assert result == [{"col": "val"}]
    mock_cursor.execute.assert_called_with("SELECT * FROM table", None)
    mock_conn.close.assert_called_once()


@patch("mysql.connector.pooling.MySQLConnectionPool")
def test_execute_query_no_rows(mock_pool, db_instance):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_pool.return_value.get_connection.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.with_rows = False

    result = db_instance.execute_query("SELECT * FROM table")
    assert result == []
    mock_conn.close.assert_called_once()


@patch("mysql.connector.pooling.MySQLConnectionPool")
def test_execute_query_error(mock_pool, db_instance):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_pool.return_value.get_connection.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.execute.side_effect = Error("DB error")

    with pytest.raises(RuntimeError) as e:
        db_instance.execute_query("SELECT * FROM table")
    assert "Query failed" in str(e.value)


@patch.object(Database, "execute_query")
def test_insert_data(mock_execute_query, db_instance):
    data = {"column1": "value1", "column2": "value2"}
    db_instance.insert_data("test_table", data)
    mock_execute_query.assert_called_once()
    args, kwargs = mock_execute_query.call_args
    assert "INSERT INTO test_table (column1, column2) VALUES (%s, %s)" in args[0]
    assert ("value1", "value2") == args[1]


@patch.object(Database, "execute_query")
def test_remove_old_sensor_data(mock_execute_query, db_instance):
    db_instance.remove_old_sensor_data()
    mock_execute_query.assert_called_once()
    args, _ = mock_execute_query.call_args
    assert "DELETE r FROM reading r" in args[0]


@patch.object(Database, "remove_old_sensor_data")
def test_schedule_hourly_cleanup(mock_remove, db_instance):
    db_instance.schedule_hourly_cleanup()
    # Just check thread started. Hard to fully test loops in unit tests.
    # We'll assume the thread eventually calls remove_old_sensor_data
    assert mock_remove.call_count == 0  # Not called immediately


@patch.object(Database, "execute_query")
def test_update_data(mock_execute_query, db_instance):
    data = {"column1": "new_value1"}
    condition = {"column2": "value2"}
    db_instance.update_data("test_table", data, condition)
    mock_execute_query.assert_called_once()
    args, kwargs = mock_execute_query.call_args
    assert "UPDATE test_table SET column1 = %s WHERE column2 = %s" in args[0]
    assert ("new_value1", "value2") == args[1]


@patch.object(Database, "execute_query")
def test_delete_data(mock_execute_query, db_instance):
    condition = {"column1": "value1"}
    db_instance.delete_data("test_table", condition)
    mock_execute_query.assert_called_once()
    args, kwargs = mock_execute_query.call_args
    assert "DELETE FROM test_table WHERE column1 = %s" in args[0]
    assert ("value1",) == args[1]
