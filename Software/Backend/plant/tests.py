import unittest
from ai import summarize_chat, flag_to_message, combine_flags, update_emotionality, chat_w_user
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage
from unittest.mock import patch
class TestAI(unittest.TestCase):
    def test_combine_flags(self):
        shared_dict = {"flag": ["test"]}
        result = combine_flags(shared_dict)
        self.assertEqual(result[0], "testWorks")
    
    def test_summarize_chat(self):
        chat_history = [SystemMessage(content="Your task currently is to only return a message containing the word 'test'")]
        message = summarize_chat(chat_history)
        self.assertIsInstance(message, AIMessage)
        print(message.content)
    def test_chat_with_user(self):
        message = "test"
        with patch('builtins.print') as mock_print:
            chat_w_user(message)
        mock_print.assert_called_once_with(message)
    def test_emo(self):
        message = "I am feeling happy"
        emotions = {"pleasure": 0, "arousal": 0, "dominance": 0}
        emotions = update_emotionality(message, "dimensionality",emotions)
        print(emotions)
        self.assertGreater(emotions["pleasure"], 0.2)
    
if __name__ == '__main__':
    unittest.main()
        