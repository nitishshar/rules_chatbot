"""Unit tests for the chat manager module."""

import pytest
import tempfile
import shutil
from pathlib import Path
from src.chat_manager import ChatManager
from src.config import settings


@pytest.fixture
def temp_chat_manager():
    """Create a temporary chat manager for testing."""
    temp_dir = tempfile.mkdtemp()
    manager = ChatManager(storage_path=temp_dir)
    yield manager
    shutil.rmtree(temp_dir)


def test_create_chat_session(temp_chat_manager):
    """Test creating a new chat session."""
    session_id = temp_chat_manager.create_chat_session()
    assert session_id is not None
    assert isinstance(session_id, str)
    assert len(session_id) > 0


def test_create_chat_session_with_title(temp_chat_manager):
    """Test creating a chat session with a title."""
    title = "Test Chat"
    session_id = temp_chat_manager.create_chat_session(title=title)
    session = temp_chat_manager.get_session(session_id)
    assert session is not None
    assert session["title"] == title


def test_add_message(temp_chat_manager):
    """Test adding messages to a session."""
    session_id = temp_chat_manager.create_chat_session()
    
    temp_chat_manager.add_message(session_id, "user", "Hello")
    temp_chat_manager.add_message(session_id, "assistant", "Hi there!")
    
    history = temp_chat_manager.get_chat_history(session_id)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hi there!"


def test_add_message_invalid_role(temp_chat_manager):
    """Test adding message with invalid role."""
    session_id = temp_chat_manager.create_chat_session()
    
    with pytest.raises(ValueError, match="Invalid role"):
        temp_chat_manager.add_message(session_id, "invalid_role", "Test")


def test_get_chat_history_nonexistent(temp_chat_manager):
    """Test getting history for non-existent session."""
    history = temp_chat_manager.get_chat_history("nonexistent_id")
    assert history == []


def test_list_all_chats(temp_chat_manager):
    """Test listing all chat sessions."""
    # Create multiple sessions
    session1 = temp_chat_manager.create_chat_session("Chat 1")
    session2 = temp_chat_manager.create_chat_session("Chat 2")
    
    temp_chat_manager.add_message(session1, "user", "Message 1")
    temp_chat_manager.add_message(session2, "user", "Message 2")
    
    chats = temp_chat_manager.list_all_chats()
    assert len(chats) >= 2
    
    # Check that both sessions are present
    session_ids = [chat["session_id"] for chat in chats]
    assert session1 in session_ids
    assert session2 in session_ids


def test_delete_chat(temp_chat_manager):
    """Test deleting a chat session."""
    session_id = temp_chat_manager.create_chat_session()
    temp_chat_manager.add_message(session_id, "user", "Test message")
    
    # Delete the session
    success = temp_chat_manager.delete_chat(session_id)
    assert success is True
    
    # Verify it's deleted
    history = temp_chat_manager.get_chat_history(session_id)
    assert history == []
    
    # Try to delete again
    success = temp_chat_manager.delete_chat(session_id)
    assert success is False


def test_delete_nonexistent_chat(temp_chat_manager):
    """Test deleting a non-existent chat."""
    success = temp_chat_manager.delete_chat("nonexistent_id")
    assert success is False


def test_update_session_title(temp_chat_manager):
    """Test updating session title."""
    session_id = temp_chat_manager.create_chat_session("Original Title")
    
    success = temp_chat_manager.update_session_title(session_id, "New Title")
    assert success is True
    
    session = temp_chat_manager.get_session(session_id)
    assert session["title"] == "New Title"


def test_get_recent_messages(temp_chat_manager):
    """Test getting recent messages."""
    session_id = temp_chat_manager.create_chat_session()
    
    # Add multiple messages
    for i in range(15):
        temp_chat_manager.add_message(session_id, "user", f"Message {i}")
    
    recent = temp_chat_manager.get_recent_messages(session_id, limit=5)
    assert len(recent) == 5
    assert recent[-1]["content"] == "Message 14"


def test_chat_history_limit(temp_chat_manager):
    """Test that chat history respects the limit."""
    session_id = temp_chat_manager.create_chat_session()
    
    # Add more messages than the limit
    limit = settings.CHAT_HISTORY_LIMIT
    for i in range(limit + 10):
        temp_chat_manager.add_message(session_id, "user", f"Message {i}")
    
    history = temp_chat_manager.get_chat_history(session_id)
    assert len(history) <= limit

