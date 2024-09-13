import time
import logging
from flask import Flask, request, jsonify
from database import Database
import json
import traceback
from agent import run_agent

app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize database
with open(".secrets/credentials.json") as f:
    credentials = json.load(f)

db_check = Database.check_db(max_retries=10)
if db_check:
    db = Database.get_instance(credentials=credentials)

@app.route('/chat', methods=['POST'])
def chat():
    start_time = time.time()
    data = request.json
    message = data.get('message')
    if not message:
        return jsonify({"error": "No message provided"}), 400

    try:
        logger.info(f"Received message: {message}")
        
        db_start = time.time()
        add_message_to_db(message, 'human')
        logger.info(f"Added message to DB in {time.time() - db_start:.2f} seconds")

        agent_start = time.time()
        shared_dict = {"flag": ["hi"], "message": message}
        logger.info(f"Calling run_agent with shared_dict: {shared_dict}")
        agent_response = run_agent(shared_dict, db, call_count=0)
        logger.info(f"Agent processing took {time.time() - agent_start:.2f} seconds")
        logger.info(f"Agent response: {agent_response}")

        plant_response = agent_response['output']
        emotionality = agent_response['emotionality']

        db_start = time.time()
        add_message_to_db(plant_response, 'ai')
        logger.info(f"Added response to DB in {time.time() - db_start:.2f} seconds")

        total_time = time.time() - start_time
        logger.info(f"Total processing time: {total_time:.2f} seconds")

        response = {
            "response": plant_response,
            "emotionality": emotionality
        }
        logger.info(f"Preparing to send response to Streamlit: {response}")
        return jsonify(response)
    except Exception as e:
        logger.error(f"Error processing message: {str(e)}")
        logger.error("Full traceback:")
        logger.error(traceback.format_exc())
        return jsonify({"error": "An error occurred processing your message"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

def add_message_to_db(message, message_type='human'):
    plant_id = 1  # Default to plant_id 1
    if message_type not in ['human', 'ai', 'system']:
        message_type = 'system'  # Default to 'system' if an invalid type is provided
    query = """
    INSERT INTO chat_history (content, message_type, processed, plant_id)
    VALUES (%s, %s, FALSE, %s)
    """
    logger.info(f"Adding message to database: {message}, type: {message_type}")
    db.execute_query(query, (message, message_type, plant_id))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)