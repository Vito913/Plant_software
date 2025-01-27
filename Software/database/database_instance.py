"""Used to interact with the database"""

import logging
import threading
import time
from typing import Any, Self


from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

from errors import DatabaseError, InitializationError


class Database:
    _instance = None
    _pool: MySQLConnectionPool | None = None

    """Starts a connection pool to the database and provides methods to interact with it"""
    def __init__(self, credentials: dict[str, str]) -> None:
        self.logger = logging.getLogger(__name__)
        self.credentials: dict[str, Any] = credentials
        self._create_pool()


    @classmethod
    def get_instance(cls, credentials: dict[str, str]) -> Self:
        """Get the singleton instance of the database"""
        if cls._instance is None:
            cls._instance = cls(credentials)
        if cls._instance._pool is None:
            cls._instance._create_pool()
        return cls._instance

    def _create_pool(self) -> None:
        """Create a connection pool to the database"""
        try:
            self._pool = MySQLConnectionPool(
                pool_name="pool",
                pool_size=10,
                **self.credentials,
            )
            self.logger.info("Connection pool created successfully")
        except Error as e:
            raise DatabaseError(f"Failed to create connection pool: {e}") from e

    def get_connection(self) -> PooledMySQLConnection:
        """Get a connection from the pool"""
        if not self._pool:
            raise InitializationError("Database", "Connection pool is not initialized")
        return self._pool.get_connection()  

    def execute_query(
        self, query: str, params: tuple[Any, ...] | None = None
    ) -> list[dict[str, Any]] | None:
        """Execute a query and return results if it's a SELECT query"""
        connection = None
        cursor = None
        try:
            connection = self.get_connection()
            cursor = connection.cursor(dictionary=True)
            cursor.execute(query, params)
            
            # Check if query is a SELECT/SHOW statement
            if query.strip().upper().startswith(('SELECT', 'SHOW')):
                results = cursor.fetchall()
                return results
            else:
                connection.commit()
                return None
                
        except Error as e:
            if connection:
                connection.rollback()
            self.logger.error(f"Database error: {str(e)}")
            raise DatabaseError(f"Query failed: {str(e)}")
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    def insert_data(self, table: str, data: dict[str, Any]) -> None:
        """Add data to a table"""
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["%s"] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        self.execute_query(query, tuple(data.values()))

    def schedule_hourly_cleanup(self) -> None:
        """Remove old sensor data every hour"""

        def cleanup() -> None:
            while True:
                self.remove_old_sensor_data()
                time.sleep(3600)  # Sleep for one hour

        cleanup_thread = threading.Thread(target=cleanup, daemon=True)
        cleanup_thread.start()

    def remove_old_sensor_data(self) -> None:
        """Remove sensor data older than 1 hour"""
        query = """
        DELETE r FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE r.timestamp < NOW() - INTERVAL 1 HOUR
        """
        self.execute_query(query, ())
