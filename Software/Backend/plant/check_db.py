import time
from database import Database
import json
from mysql.connector import Error
import logging

logger = logging.getLogger(__name__)

def check_db():
    with open('./.secrets/credentials.json', 'r') as f:
        credentials = json.load(f)
    
    while True:
        logger.info("Checking database connection")
        try:
            database = Database(credentials)
            db = database.get_connection()
            if db.is_connected():
                logger.info("Connected to the database")
                # get all of the tables and log them
                cursor = db.cursor()
                cursor.execute("SHOW TABLES")
                tables = cursor.fetchall()
                logger.info(f"Tables: {tables}")
                cursor.close()
                database.close()
                break
        except Error as e:
            print(e)
            time.sleep(5)

if __name__ == "__main__":
    check_db()