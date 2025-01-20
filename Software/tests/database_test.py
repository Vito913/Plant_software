from typing import Any
import unittest
from unittest.mock import MagicMock, patch
from mysql.connector import Error
from errors import DatabaseError, InitializationError
from database import DatabasePool

class TestDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials: dict[str, str] = {
            'host': 'test_host',
            'user': 'test_user',
            'password': 'test_password',
            'database': 'test_db',
        }

        # Create mock objects
        self.mock_cursor = MagicMock()
        self.mock_connection = MagicMock()
        self.mock_pool = MagicMock()

        # Configure the mocks
        self.mock_connection.cursor.return_value = self.mock_cursor
        self.mock_pool.get_connection.return_value = self.mock_connection

    # @patch('mysql.connector.pooling.MySQLConnectionPool')
    # def test_create_pool_success(self, mock_pool_class):
    #     mock_pool_class.return_value = self.mock_pool
    #     db = Database(self.credentials)
    #     mock_pool_class.assert_called_once()
    #     self.assertEqual(db._pool, self.mock_pool)

    @patch('mysql.connector.pooling.MySQLConnectionPool')
    def test_create_pool_failure(self, mock_pool_class: MagicMock) -> None:
        mock_pool_class.side_effect = Error(msg="Connection failed")
        with self.assertRaises(expected_exception=DatabaseError):
            DatabasePool(credentials=self.credentials)

    def test_get_connection_no_pool(self) -> None:
        db = DatabasePool.__new__(DatabasePool)
        db._pool = None
        with self.assertRaises(InitializationError):
            db.get_connection()

    @patch('mysql.connector.pooling.MySQLConnectionPool')
    def test_get_connection_success(self, mock_pool_class: MagicMock) -> None:
        # Mock the MySQLConnectionPool
        mock_pool_class.return_value = self.mock_pool

        # Instantiate the Database with mocks
        db = DatabasePool.get_instance(credentials=self.credentials)

        # Call the method under test
        connection = db.get_connection()

        # Assertions
        self.assertEqual(connection, self.mock_connection)
        self.mock_pool.get_connection.assert_called_once()
        

    @patch('mysql.connector.pooling.MySQLConnectionPool')
    def test_execute_query(self, mock_pool_class: MagicMock) -> None:
        # Mock the MySQLConnectionPool
        mock_pool_class.return_value = self.mock_pool

        # Instantiate the Database with mocks
        db = DatabasePool.get_instance(credentials=self.credentials)
        query = "SELECT * FROM test_table"
        params = None

        # Configure the cursor behavior
        self.mock_cursor.with_rows = True
        self.mock_cursor.fetchall.return_value = [{'id': 1, 'name': 'Test'}]

        # Call the method under test
        result: list[dict[str, Any]] = db.execute_query(query=query, params=params)

        # Assertions
        self.assertEqual(first=result, second=[{'id': 1, 'name': 'Test'}])
        self.mock_cursor.execute.assert_called_once_with(query)
        self.mock_cursor.fetchall.assert_called_once()
        self.mock_cursor.close.assert_called_once()
        self.mock_connection.close.assert_called_once()


    @patch('mysql.connector.pooling.MySQLConnectionPool')
    def test_singleton_pattern(self, mock_pool_class: MagicMock) -> None:
        # Mock the MySQLConnectionPool
        mock_pool_class.return_value = self.mock_pool

        # Instantiate the Database multiple times
        db1: DatabasePool = DatabasePool.get_instance(credentials=self.credentials)
        db2: DatabasePool = DatabasePool.get_instance(credentials=self.credentials)

        # Assertions
        self.assertIs(db1, db2)
        mock_pool_class.assert_called_once()