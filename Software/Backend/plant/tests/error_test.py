import unittest
from errors.custom_errors import InitializationError, DatabaseError, MQTTError, ChromaError

class TestCustomErrors(unittest.TestCase):
    
    def test_initialization_error(self):
        with self.assertRaises(InitializationError) as context:
            raise InitializationError("test_component", "test message")
        self.assertEqual(str(context.exception), 
                        "InitializationError in test_component: test message")

    def test_database_error_basic(self):
        with self.assertRaises(DatabaseError) as context:
            raise DatabaseError("test message")
        self.assertEqual(str(context.exception), 
                        "DatabaseError: test message\n\n")

    def test_database_error_full(self):
        with self.assertRaises(DatabaseError) as context:
            raise DatabaseError("test message", error_code="ERR001", query="SELECT * FROM test")
        self.assertEqual(str(context.exception),
                        "DatabaseError: test message\nError code: ERR001\nQuery: SELECT * FROM test")

    def test_mqtt_error_basic(self):
        with self.assertRaises(MQTTError) as context:
            raise MQTTError("test message")
        self.assertEqual(str(context.exception),
                        "MQTTError: test message\n")

    def test_mqtt_error_with_topic(self):
        with self.assertRaises(MQTTError) as context:
            raise MQTTError("test message", topic="test/topic")
        self.assertEqual(str(context.exception),
                        "MQTTError: test message\nTopic: test/topic")

    def test_chroma_error_basic(self):
        with self.assertRaises(ChromaError) as context:
            raise ChromaError("test message")
        self.assertEqual(str(context.exception),
                        "ChromaError: test message\n")

    def test_chroma_error_with_details(self):
        with self.assertRaises(ChromaError) as context:
            raise ChromaError("test message", details="test details")
        self.assertEqual(str(context.exception),
                        "ChromaError: test message\nDetails: test details")

if __name__ == '__main__':
    unittest.main()