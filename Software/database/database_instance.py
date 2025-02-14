"""Used to interact with the database"""

import logging
import threading
import time
from typing import Any, Self, TypeAlias

from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

from errors import DatabaseError, InitializationError

# Type alias for query results
QueryResult: TypeAlias = list[dict[str, Any]] | None


class Database:
    """A singleton database connection manager that provides a connection pool and query execution methods.

    This class manages database connections using a connection pool and provides methods
    for executing queries and managing data. It follows the singleton pattern to ensure
    only one database connection pool exists.

    Attributes:
        logger: The logger instance for this class
        credentials: Dictionary containing database connection credentials
        _pool: The MySQL connection pool instance
        _instance: The singleton instance of this class
    """

    _instance: Self | None = None
    _pool: MySQLConnectionPool | None = None

    def __init__(self, credentials: dict[str, str]) -> None:
        """Initialize the database manager with connection credentials.

        Args:
            credentials: A dictionary containing database connection parameters
                Must include: host, user, password, database

        Raises:
            DatabaseError: If connection pool creation fails
        """
        self.logger = logging.getLogger(__name__)
        self.credentials: dict[str, Any] = credentials
        self._create_pool()

    @classmethod
    def get_instance(cls, credentials: dict[str, str]) -> Self:
        """Get or create the singleton instance of the database manager.

        Args:
            credentials: Database connection credentials

        Returns:
            The singleton Database instance

        Raises:
            DatabaseError: If instance creation or pool initialization fails
        """
        if cls._instance is None:
            cls._instance = cls(credentials)
        if cls._instance._pool is None:
            cls._instance._create_pool()
        return cls._instance

    def _create_pool(self) -> None:
        """Create a connection pool to the database.

        Raises:
            DatabaseError: If pool creation fails
        """
        try:
            if not all(
                key in self.credentials
                for key in ["host", "user", "password", "database"]
            ):
                raise DatabaseError("Missing required credentials")

            self._pool = MySQLConnectionPool(
                pool_name="pool",
                pool_size=10,
                **self.credentials,
            )
            self.logger.info("Connection pool created successfully")
        except Error as e:
            self.logger.error("Failed to create connection pool: %s", str(e))
            raise DatabaseError(f"Failed to create connection pool: {e}") from e

    def get_connection(self) -> PooledMySQLConnection:
        """Get a connection from the pool.

        Returns:
            A pooled MySQL connection

        Raises:
            InitializationError: If the connection pool is not initialized
        """
        if not self._pool:
            self.logger.error("Attempted to get connection from uninitialized pool")
            raise InitializationError("Database", "Connection pool is not initialized")
        return self._pool.get_connection()

    def execute_query(
        self, query: str, params: tuple[Any, ...] | None = None
    ) -> QueryResult:
        """Execute a SQL query and return results for SELECT queries.

        Args:
            query: The SQL query to execute
            params: Optional tuple of parameters for the query

        Returns:
            List of dictionaries containing query results for SELECT queries,
            None for other query types

        Raises:
            DatabaseError: If query execution fails
        """
        if not query.strip():
            raise DatabaseError("Empty query string")

        connection = None
        cursor = None
        try:
            self.logger.debug("Executing query: %s with params: %s", query, params)
            connection = self.get_connection()
            with connection.cursor(dictionary=True) as cursor:
                cursor.execute(query, params)

                if query.strip().upper().startswith(("SELECT", "SHOW")):
                    results = cursor.fetchall()
                    self.logger.debug("Query returned %d results", len(results) if results else 0)
                    return results
                else:
                    connection.commit()
                    self.logger.debug("Query executed successfully (non-SELECT)")
                    return None
            
        except Error as e:
            if connection:
                connection.rollback()
            self.logger.error("Database error: %s", str(e))
            raise DatabaseError(f"Query failed: {str(e)}", query=query)
        finally:
            if connection:
                connection.close()

    def insert_data(self, table: str, data: dict[str, Any]) -> None:
        """Add data to a specified table.

        Args:
            table: The name of the table to insert into
            data: Dictionary containing column names and values

        Raises:
            DatabaseError: If the insert operation fails
        """
        if not table or not data:
            raise DatabaseError("Invalid table name or empty data")

        self.logger.debug("Inserting into %s: %s", table, data)
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["%s"] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        self.execute_query(query, tuple(data.values()))

    def schedule_hourly_cleanup(self) -> None:
        """Schedule automatic hourly cleanup of old sensor data.

        Creates a daemon thread that runs continuously to remove old sensor data.
        """

        def cleanup() -> None:
            while True:
                try:
                    self.remove_old_sensor_data()
                except Exception as e:
                    self.logger.error("Error in cleanup thread: %s", str(e))
                time.sleep(3600)  # Sleep for one hour

        cleanup_thread = threading.Thread(target=cleanup, daemon=True)
        cleanup_thread.start()
        self.logger.info("Hourly cleanup scheduled successfully")

    def remove_old_sensor_data(self) -> None:
        """Remove sensor data older than 1 hour.

        Raises:
            DatabaseError: If the deletion operation fails
        """
        query = """
        DELETE r FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE r.timestamp < NOW() - INTERVAL 1 HOUR
        """
        try:
            self.execute_query(query, ())
            self.logger.info("Successfully removed old sensor data")
        except DatabaseError as e:
            self.logger.error("Failed to remove old sensor data: %s", str(e))
            raise
