import requests
import time

FLASK_URL = "http://localhost:5000"

def send_message(message):
    response = requests.post(f"{FLASK_URL}/send_message", json={"message": message})
    return response.json()

def get_response():
    response = requests.get(f"{FLASK_URL}/get_response")
    return response.json()

def chat_interface():
    print("Welcome to the Plant Chat Interface!")
    print("Type 'exit' to quit the chat.")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            break

        # Send the message to the Flask app
        send_result = send_message(user_input)
        if send_result.get("success"):
            print("Message sent successfully. Waiting for response...")

            # Wait for a response (you might want to implement a timeout)
            for _ in range(30):  # Wait up to 30 seconds
                time.sleep(1)
                response = get_response()
                if response.get("success"):
                    print(f"Plant: {response['message']}")
                    break
            else:
                print("No response received within the timeout period.")
        else:
            print(f"Failed to send message: {send_result.get('error', 'Unknown error')}")

if __name__ == "__main__":
    chat_interface()