import mysql.connector
import json

class Database:
    def __init__(self,credentials):
        
        self.db = mysql.connector.connect(
            host=credentials['host'],
            user=credentials['user'],
            password=credentials['password'],
            database=credentials['database']
        )
    def get_connection(self):
        return self.db
    def close(self):
        self.db.close()
