"""
Unit and Integration Tests for AI Chatbot
Tests core modular functions:
- Environment loading
- Session state initialization
- Conversation export formatting
- Stream error handling
- Provider routing
"""

import sys
import unittest
from unittest.mock import MagicMock, patch
import streamlit as st

# Import functions from app
import app

class TestAIChatbot(unittest.TestCase):

    def setUp(self):
        # Clear streamlit session state before each test
        for key in list(st.session_state.keys()):
            del st.session_state[key]

    def test_init_session(self):
        """Test that session state initializes properly."""
        self.assertNotIn("messages", st.session_state)
        self.assertNotIn("system_prompt", st.session_state)
        
        app.init_session()
        
        self.assertIn("messages", st.session_state)
        self.assertEqual(st.session_state.messages, [])
        self.assertIn("system_prompt", st.session_state)
        self.assertIn("Urdu", st.session_state.system_prompt)

    def test_format_chat_history_for_download(self):
        """Test formatting of chat history export."""
        messages = [
            {"role": "user", "content": "Hello, who are you?", "timestamp": "12:00:00"},
            {"role": "assistant", "content": "I am an AI assistant.", "timestamp": "12:00:02"}
        ]
        
        output = app.format_chat_history_for_download(
            messages,
            provider="Anthropic Claude",
            model="claude-3-5-sonnet-20241022"
        )
        
        self.assertIn("AI CHATBOT - CONVERSATION EXPORT", output)
        self.assertIn("Active Provider  : Anthropic Claude", output)
        self.assertIn("Active Model     : claude-3-5-sonnet-20241022", output)
        self.assertIn("[1] USER (12:00:00):", output)
        self.assertIn("Hello, who are you?", output)
        self.assertIn("[2] AI ASSISTANT (12:00:02):", output)
        self.assertIn("I am an AI assistant.", output)

    def test_invalid_provider_raises_error(self):
        """Test that an invalid provider name raises a ValueError."""
        with self.assertRaises(ValueError):
            app.get_response(
                provider="Invalid Provider",
                model_name="xyz",
                api_key="123",
                system_prompt="prompt",
                messages=[],
                temperature=0.7
            )

    def test_claude_stream_formatting(self):
        """Test Claude stream invokes Anthropic SDK with expected message structure."""
        with patch("app.anthropic.Anthropic") as mock_anthropic_class:
            mock_client = MagicMock()
            mock_anthropic_class.return_value = mock_client
            
            # Setup mock stream context manager
            mock_stream = MagicMock()
            mock_stream.text_stream = ["Hello", " world", "!"]
            mock_client.messages.stream.return_value.__enter__.return_value = mock_stream
            
            messages = [
                {"role": "user", "content": "Hi", "timestamp": "10:00"},
                {"role": "assistant", "content": "Hello!", "timestamp": "10:01"},
                {"role": "user", "content": "How are you?", "timestamp": "10:02"}
            ]
            
            stream = app.get_claude_stream(
                api_key="test-key",
                model_name="claude-3-5-sonnet-20241022",
                system_prompt="Test system prompt",
                messages=messages,
                temperature=0.5
            )
            
            result = list(stream)
            self.assertEqual(result, ["Hello", " world", "!"])
            
            # Verify call arguments
            mock_client.messages.stream.assert_called_once_with(
                model="claude-3-5-sonnet-20241022",
                max_tokens=2048,
                temperature=0.5,
                system="Test system prompt",
                messages=[
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "How are you?"}
                ]
            )

    def test_gemini_stream_formatting(self):
        """Test Gemini stream invokes google.generativeai with expected history structure."""
        with patch("app.genai.GenerativeModel") as mock_model_class, \
             patch("app.genai.configure") as mock_configure:
            
            mock_model = MagicMock()
            mock_model_class.return_value = mock_model
            mock_chat = MagicMock()
            mock_model.start_chat.return_value = mock_chat
            
            chunk1 = MagicMock(text="Assalam ")
            chunk2 = MagicMock(text="o Alaikum!")
            mock_chat.send_message.return_value = [chunk1, chunk2]
            
            messages = [
                {"role": "user", "content": "Salam", "timestamp": "10:00"},
                {"role": "assistant", "content": "Walaikum Assalam", "timestamp": "10:01"},
                {"role": "user", "content": "Kese hain aap?", "timestamp": "10:02"}
            ]
            
            stream = app.get_gemini_stream(
                api_key="gemini-key",
                model_name="gemini-1.5-flash",
                system_prompt="System prompt",
                messages=messages,
                temperature=0.7
            )
            
            result = list(stream)
            self.assertEqual(result, ["Assalam ", "o Alaikum!"])
            
            # Verify configure was called
            mock_configure.assert_called_once_with(api_key="gemini-key")
            
            # Verify history was converted to user/model roles
            mock_model.start_chat.assert_called_once_with(history=[
                {"role": "user", "parts": ["Salam"]},
                {"role": "model", "parts": ["Walaikum Assalam"]}
            ])
            mock_chat.send_message.assert_called_once_with("Kese hain aap?", stream=True)

if __name__ == "__main__":
    unittest.main()
