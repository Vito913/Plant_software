from flask import Flask, request, jsonify
from database import Database
import json
import time

app = Flask(__name__)

# Add a delay before connecting to the database
print("Waiting for 25 seconds before connecting to the database...")
time.sleep(25)

app = Flask(__name__)

# Load database credentials
with open("./.secrets/credentials.json", 'r') as f:
    credentials = json.load(f)

db = Database.get_instance(credentials)

@app.route('/send_message', methods=['POST'])
def send_message():
    data = request.json
    user_message = data['message']
    plant_id = data.get('plant_id', 1)  # Default to plant_id 1 if not specified

    # Save user message to database
    query = """
    INSERT INTO chat_history (content, message_type, processed, plant_id)
    VALUES (%s, 'human', FALSE, %s)
    """
    db.execute_query(query, (user_message, plant_id))

    return jsonify({"status": "Message sent successfully"})

@app.route('/get_latest_messages', methods=['GET'])
def get_latest_messages():
    plant_id = request.args.get('plant_id', 1)  # Default to plant_id 1 if not specified
    limit = request.args.get('limit', 10)  # Default to last 10 messages

    query = """
    SELECT content, message_type, timestamp
    FROM chat_history
    WHERE plant_id = %s
    ORDER BY timestamp DESC
    LIMIT %s
    """
    messages = db.execute_query(query, (plant_id, limit))

    return jsonify(messages)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)