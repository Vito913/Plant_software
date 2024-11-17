"""Used to interact with the database"""
import logging
import threading
import time
from typing import Any
from typing import Self

from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

from errors.custom_errors import DatabaseError, InitializationError

logger = logging.getLogger(__name__)


class Database:
    """Starts a connection pool to the database and provides methods to interact with it"""
    _instance = None
    _pool = None

    @classmethod
    def get_instance(cls, credentials:dict[str,str]) -> Self:
        """Get the singleton instance of the database"""
        if cls._instance is None:
            cls._instance = cls(credentials)
        return cls._instance

    def __init__(self, credentials:dict[str,str]) -> None:
        self.credentials: dict[str, Any] = credentials
        self._create_pool()

    def _create_pool(self) -> None:
        """Create a connection pool to the database"""
        try:
            self._pool = MySQLConnectionPool(
                pool_name="pool",
                pool_size=5,
                host=self.credentials.get("host", "db"),  # Default to 'db' for Docker
                user=self.credentials["user"],
                password=self.credentials["password"],
                database=self.credentials["database"],
                port=self.credentials.get("port", 3306),
            )
            logger.info("Connection pool created successfully")
        except Error as e:
            logger.error("Error creating connection pool: %s", e)
            raise DatabaseError(f"Failed to create connection pool: {e}") from e

    def get_connection(self) -> PooledMySQLConnection:
        """Get a connection from the pool"""
        if self._pool is None:
            raise InitializationError("Database", "Connection pool is not initialized")
        try:
            return self._pool.get_connection()  # type: ignore
        except Error as e:
            logger.error("Error getting connection from pool: %s", e)
            raise DatabaseError(f"Failed to get connection from pool: {e}") from e

    def execute_query(
        self, query: str, params: tuple[str | bool | int | float, ...] | None
    ) -> list[dict[str, Any]]:
        """Execute a query and return the results"""
        connection: PooledMySQLConnection = self.get_connection()
        cursor = connection.cursor(dictionary=True)
        try:
            if params:
                cursor.execute(query, params)
                logger.debug("Executing query: %s with params: %s", query, params)
            else:
                cursor.execute(query)
                logger.debug("Executing query: %s", query)
            if cursor.with_rows:
                results = cursor.fetchall()
            else:
                results = []
                connection.commit()
            return results if results else []
        except Error as e:
            logger.error("Error executing query: %s", e)
            raise DatabaseError(f"Error executing query: {e}") from e
        finally:
            cursor.close()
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

    @classmethod
    def check_db(
        cls, db_credentials: dict[str, str], max_retries: int = 5, delay: int = 10
    ) -> bool:
        """checks if the database is ready to accept connections"""
        for attempt in range(max_retries):
            logger.info(
                "Checking database connection (Attempt %d/%d)",
                attempt + 1,
                max_retries
            )
            try:
                database = cls.get_instance(db_credentials)
                connection = database.get_connection()
                if connection.is_connected():
                    logger.info("Connected to the database")
                    tables = database.execute_query("SHOW TABLES", params=())
                    logger.info("Tables: %s", tables)
                    connection.close()
                    return True
            except (Error, DatabaseError, InitializationError) as e:
                logger.warning("Database still not finished initializing: %s", e)
                if attempt < max_retries - 1:
                    time.sleep(delay)
                else:
                    raise DatabaseError(
                        "Failed to connect to the database after maximum retries"
                    ) from e
        return False
