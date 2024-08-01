import mysql.connector
from mysql.connector import Error

class Database:
    def __init__(self, credentials):
        self.credentials = credentials
        self.db = None
        self.connect()

    def connect(self):
        try:
            self.db = mysql.connector.connect(
                host=self.credentials['host'],
                user=self.credentials['user'],
                password=self.credentials['password'],
                database=self.credentials['database']
            )
        except Error as e:
            print(f"Error connecting to MySQL database: {e}")

    def get_connection(self):
        if not self.db or not self.db.is_connected():
            self.connect()
        return self.db

    def ensure_connection(self):
        try:
            if not self.db or not self.db.is_connected():
                self.connect()
                if not self.db or not self.db.is_connected():
                    raise Error("Failed to establish database connection")
        except Error as e:
            print(f"Error ensuring database connection: {e}")
            raise

    def close(self):
        if self.db and self.db.is_connected():
            self.db.close()