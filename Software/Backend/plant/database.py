from typing import Any
from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection
import logging
import time
import threading
from custom_errors import DatabaseError
logger = logging.getLogger(__name__)

class Database:
    _instance = None
    _pool = None

    @classmethod
    def get_instance(cls, credentials):
        if cls._instance is None:
            cls._instance = cls(credentials)
        return cls._instance
    
    def __init__(self, credentials):
        self.credentials = credentials
        self._create_pool()
        
    def _create_pool(self) -> None:
        try:
            self._pool = MySQLConnectionPool(
                pool_name="pool",
                pool_size=5,
                host=self.credentials.get('host', 'db'),  # Default to 'db' for Docker
                user=self.credentials['user'],
                password=self.credentials['password'],
                database=self.credentials['database'],
                port=self.credentials.get('port', 3306)
            )
            logger.info("Connection pool created successfully")
        except Error as e:
            logger.error(f"Error creating connection pool: {e}")
            raise DatabaseError(f"Failed to create connection pool: {e}") from e
    
    def get_connection(self) -> PooledMySQLConnection:
        if self._pool is None:
            raise DatabaseError("Connection pool is not initialized")
        try:
            return self._pool.get_connection()
        except Error as e:
            logger.error(f"Error getting connection from pool: {e}")
            raise DatabaseError(f"Failed to get connection from pool: {e}") from e
    
    def execute_query(self, query: str, params: tuple[str | bool | int | float, ...] | None) -> list[dict[str, Any]]:
        connection = self.get_connection()
        cursor = connection.cursor(dictionary=True)
        try:
            if params:
                cursor.execute(query, params)
            else:
                logger.info(f"Executing query: {query}")
                cursor.execute(query)
            if cursor.with_rows:
                results = cursor.fetchall()
            else:
                results = []
                connection.commit()
            if not results and cursor.with_rows:
                raise ValueError("Query returned no results")
            return results
        except Error as e:
            logger.error(f"Error executing query: {e}")
            raise DatabaseError(f"Error executing query: {e}") from e
        finally:
            cursor.close()
            connection.close()

    def insert_data(self, table: str, data: dict[str, Any]) -> None:
        columns = ', '.join(data.keys())
        placeholders = ', '.join(['%s'] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        self.execute_query(query, tuple(data.values()))

    def schedule_hourly_cleanup(self) -> None:
        def cleanup():
            while True:
                self.remove_old_sensor_data()
                time.sleep(3600)  # Sleep for one hour

        cleanup_thread = threading.Thread(target=cleanup, daemon=True)
        cleanup_thread.start()

    def remove_old_sensor_data(self) -> None:
        query = """
        DELETE r FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE r.timestamp < NOW() - INTERVAL 1 HOUR
        """
        self.execute_query(query, ())
        
    @classmethod
    def check_db(cls, max_retries: int = 5, db_credentials: dict[str, str] = {}) -> bool:
        for attempt in range(max_retries):
            logger.info(f"Checking database connection (Attempt {attempt + 1}/{max_retries})")
            try:
                database = cls.get_instance(db_credentials)
                connection = database.get_connection()
                if connection.is_connected():
                    logger.info("Connected to the database")
                    tables = database.execute_query("SHOW TABLES", params=())
                    logger.info(f"Tables: {tables}")
                    connection.close()
                    return True
            except DatabaseError as e:
                logger.warning(f"Database connection error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(10)
                else:
                    raise DatabaseError("Failed to connect to the database after maximum retries")
        return False
