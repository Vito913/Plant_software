"""Used to interact with the database."""

import logging
from typing import Any, Self

from mysql.connector import Error
from mysql.connector.pooling import MySQLConnectionPool, PooledMySQLConnection

from src.errors import DatabaseError, InitializationError
from src.used_types import DatabaseProtocol, QueryResult
from src.utils.logging_config import get_component_logger


class Database(DatabaseProtocol):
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
    logger: logging.Logger = get_component_logger(
        component="database",
        name="instance",
        tqdm_compatible=False,
        level=logging.INFO,
    )

    def __init__(self, credentials: dict[str, str]) -> None:
        """Initialize the database manager with connection credentials.

        Args:
            credentials: A dictionary containing database connection parameters
                Must include: host, user, password, database

        Raises:
            DatabaseError: If connection pool creation fails
        """
        self.logger = Database.logger
        self.credentials: dict[str, str] = credentials
        self.logger.info("Database instance initializing")
        self.create_pool()

    @classmethod
    def get_instance(cls, credentials: dict[str, str], verbose: bool) -> Self:
        """Get or create the singleton instance of the database manager.

        Args:
            credentials: Database connection credentials
            verbose: Whether to enable verbose logging
        Returns:
            The singleton Database instance
        """
        if cls._instance is None:
            cls._instance = cls(credentials)
            cls.logger.debug("Created new Database singleton instance")
        if cls._pool is None:
            cls._instance.create_pool()
            cls.logger.debug("Created new connection pool for existing instance")
        if verbose:
            cls.logger = get_component_logger(
                component="database",
                name="instance",
                tqdm_compatible=False,
                level=verbose,
            )

        return cls._instance

    def create_pool(self) -> None:
        """Create a connection pool to the database.

        Raises:
            DatabaseError: If pool creation fails
        """
        try:
            if not all(key in self.credentials for key in ["host", "user", "password", "database"]):
                self.logger.error(
                    "Missing required credentials: %s",
                    {key: key in self.credentials for key in ["host", "user", "password", "database"]},
                )
                raise DatabaseError(message="Missing required credentials")

            self.logger.debug(
                "Attempting to create pool with size=10, host=%s, db=%s",
                self.credentials.get("host"),
                self.credentials.get("database"),
            )
            self._pool = MySQLConnectionPool(
                pool_name="pool",
                pool_size=10,
                pool_reset_session=True,
                **self.credentials,
            )
            self.logger.info("Connection pool created successfully")
        except Exception as e:
            raise DatabaseError(message=f"Failed to create connection pool: {e}") from e

    def get_connection(self) -> PooledMySQLConnection:
        """Get a connection from the pool.

        Returns:
            A pooled MySQL connection

        Raises:
            InitializationError: If the connection pool is not initialized
        """
        if not self._pool:
            self.logger.error("Connection pool not initialized during get_connection() call")
            raise InitializationError(component="Database", message="Connection pool is not initialized")
        self.logger.debug("Getting connection from pool")
        return self._pool.get_connection()

    def execute_query(self, query: str, params: tuple[Any, ...] | None = None) -> QueryResult:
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
            self.logger.error("Empty query string provided to execute_query")
            raise DatabaseError(message="Empty query string")

        connection = None
        cursor = None
        try:
            self.logger.debug("Executing query: %s with params: %s", query, params)
            connection = self.get_connection()
            with connection.cursor(dictionary=True) as cursor:
                cursor.execute(query, params)

                if query.strip().upper().startswith(("SELECT", "SHOW")):
                    results: list[dict[str, Any]] = cursor.fetchall()
                    self.logger.debug("Query returned %d results", len(results) if results else 0)
                    return results

                connection.commit()
                self.logger.debug("Query executed successfully (non-SELECT), affected rows: %d", cursor.rowcount)
                return None

        except Error as e:
            if connection:
                connection.rollback()
                self.logger.debug("Query failed, transaction rolled back")
            raise DatabaseError(message=f"Query failed: {e}", query=query) from e
        finally:
            if connection:
                connection.close()
                self.logger.debug("Database connection returned to pool")

    def insert_data(self, table: str, data: dict[str, Any], return_id: bool) -> int | None:
        """Add data to a specified table.

        Args:
            table: The name of the table to insert into
            data: Dictionary containing column names and values
            return_id: If True, returns the last inserted ID (for auto-increment keys)

        Returns:
            The last inserted ID if return_id is True, otherwise None

        Raises:
            DatabaseError: If the insert operation fails
        """
        self.logger.debug("Inserting into %s: %s", table, data)
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["%s"] * len(data))
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        self.logger.debug("Generated INSERT query: %s", query)

        connection = None
        cursor = None
        try:
            connection = self.get_connection()
            with connection.cursor() as cursor:
                cursor.execute(query, tuple(data.values()))
                connection.commit()

                if return_id:
                    # Get the last inserted ID
                    last_id = cursor.lastrowid
                    self.logger.debug("Inserted record with ID: %s", last_id)
                    return last_id
                return None

        except Error as e:
            if connection:
                connection.rollback()
            self.logger.exception("Failed to insert data into %s", table)
            raise DatabaseError(message=f"Insert failed: {e}", query=query) from e
        finally:
            if connection:
                connection.close()
                self.logger.debug("Database connection returned to pool")
