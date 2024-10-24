from typing import Any, Dict
from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool
import logging
import json
import time
import threading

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
        
    def _create_pool(self):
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
            raise
    
    def get_connection(self):
        if self._pool is None:
            raise Error("Connection pool is not initialized")
        try:
            return self._pool.get_connection()
        except Error as err:
            logger.error(f"Error getting connection from pool: {err}")
            raise
    
    def execute_query(self, query: str, params: tuple):
        connection = None
        cursor = None
        try:
            connection = self.get_connection()
            cursor = connection.cursor(dictionary=True)
            if params:
                cursor.execute(query, params)
            else:
                logger.info(f"Executing query: {query}")
                cursor.execute(query)
            if cursor.with_rows:
                results = cursor.fetchall()
            else:
                results = None
                connection.commit()
            return results
        except Error as err:
            logger.error(f"Error executing query: {err}")
            if connection:
                connection.rollback()
            raise
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    def insert_data(self, table:str, data:dict):
        columns = ', '.join(data.keys())
        placeholders = ', '.join(['%s'] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        return self.execute_query(query, tuple(data.values()))


    def schedule_hourly_cleanup(self):
        def cleanup():
            while True:
                self.remove_old_sensor_data()
                time.sleep(3600)  # Sleep for one hour

        cleanup_thread = threading.Thread(target=cleanup, daemon=True)
        cleanup_thread.start()

    def remove_old_sensor_data(self):
        query = """
        DELETE r FROM reading r
        JOIN sensor s ON r.sensor_id = s.sensor_id
        WHERE r.timestamp < NOW() - INTERVAL 1 HOUR
        """
        self.execute_query(query, ())
        
    @classmethod
    def check_db(cls, max_retries:int =5,db_credentials:Dict[str,Any] ={})->bool:
        try:
            with open('./.secrets/credentials.json', 'r') as f:
                credentials = json.load(f)
        except FileNotFoundError:
            logger.error("Credentials file not found. Ensure .secrets/credentials.json exists.")
            return False
        except json.JSONDecodeError:
            logger.error("Invalid JSON in credentials file.")
            return False
        
        for attempt in range(max_retries):
            logger.info(f"Checking database connection (Attempt {attempt + 1}/{max_retries})")
            try:
                database = cls.get_instance(credentials)
                connection = database.get_connection()
                if connection.is_connected():
                    logger.info("Connected to the database")
                    tables = database.execute_query("SHOW TABLES",params=())
                    logger.info(f"Tables: {tables}")
                    connection.close()
                    return True
            except Error as e:
                logger.error(f"Database connection error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                else:
                    logger.critical("Failed to connect to the database after maximum retries")
                    raise
        return False
