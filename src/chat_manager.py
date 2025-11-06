"""Chat history and session management with persistence."""

import logging
import json
import threading
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
import uuid

from src.data_models import ChatSession, ChatMessage
from src.config import settings

logger = logging.getLogger(__name__)


class ChatManager:
    """Manager for chat sessions with thread-safe operations and persistence."""
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize chat manager.
        
        Args:
            storage_path: Optional path for storing chat history (defaults to config)
        """
        self.storage_path = Path(storage_path or settings.CHAT_STORAGE_PATH)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache of sessions
        self._sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()
        
        # Load existing sessions
        self._load_all_sessions()
    
    def create_chat_session(self, title: Optional[str] = None) -> str:
        """
        Create a new chat session.
        
        Args:
            title: Optional session title
        
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        
        with self._lock:
            session = ChatSession(
                session_id=session_id,
                title=title or f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            )
            self._sessions[session_id] = session
            self._save_session(session)
        
        logger.info(f"Created new chat session: {session_id}")
        return session_id
    
    def get_chat_history(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get chat history for a session.
        
        Args:
            session_id: Session identifier
        
        Returns:
            List of message dictionaries
        """
        session = self._get_session(session_id)
        if not session:
            return []
        
        return [msg.to_dict() for msg in session.messages]
    
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add a message to a chat session.
        
        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional metadata
        """
        if role not in ["user", "assistant", "system"]:
            raise ValueError(f"Invalid role: {role}. Must be 'user', 'assistant', or 'system'")
        
        session = self._get_session(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")
        
        with self._lock:
            # Enforce message limit
            if len(session.messages) >= settings.CHAT_HISTORY_LIMIT:
                # Remove oldest messages
                excess = len(session.messages) - settings.CHAT_HISTORY_LIMIT + 1
                session.messages = session.messages[excess:]
            
            session.add_message(role, content, metadata)
            self._save_session(session)
        
        logger.debug(f"Added {role} message to session {session_id}")
    
    def list_all_chats(self) -> List[Dict[str, Any]]:
        """
        List all chat sessions with metadata.
        
        Returns:
            List of session dictionaries with metadata
        """
        with self._lock:
            sessions = []
            for session in self._sessions.values():
                session_data = {
                    "session_id": session.session_id,
                    "title": session.title or "Untitled",
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.updated_at.isoformat(),
                    "message_count": len(session.messages),
                    "last_message": session.messages[-1].content[:100] + "..." if session.messages else None
                }
                sessions.append(session_data)
            
            # Sort by updated_at (most recent first)
            sessions.sort(key=lambda x: x["updated_at"], reverse=True)
            return sessions
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get full session data.
        
        Args:
            session_id: Session identifier
        
        Returns:
            Session dictionary or None if not found
        """
        session = self._get_session(session_id)
        if not session:
            return None
        
        return session.to_dict()
    
    def delete_chat(self, session_id: str) -> bool:
        """
        Delete a chat session.
        
        Args:
            session_id: Session identifier
        
        Returns:
            True if deleted, False if not found
        """
        with self._lock:
            if session_id not in self._sessions:
                return False
            
            # Delete from memory
            del self._sessions[session_id]
            
            # Delete from disk
            session_file = self.storage_path / f"{session_id}.json"
            if session_file.exists():
                try:
                    session_file.unlink()
                    logger.info(f"Deleted session file: {session_id}")
                except Exception as e:
                    logger.error(f"Error deleting session file: {e}")
        
        logger.info(f"Deleted chat session: {session_id}")
        return True
    
    def update_session_title(self, session_id: str, title: str) -> bool:
        """
        Update session title.
        
        Args:
            session_id: Session identifier
            title: New title
        
        Returns:
            True if updated, False if not found
        """
        session = self._get_session(session_id)
        if not session:
            return False
        
        with self._lock:
            session.title = title
            self._save_session(session)
        
        return True
    
    def _get_session(self, session_id: str) -> Optional[ChatSession]:
        """Get session from cache or load from disk."""
        if session_id in self._sessions:
            return self._sessions[session_id]
        
        # Try to load from disk
        session_file = self.storage_path / f"{session_id}.json"
        if session_file.exists():
            try:
                session = self._load_session(session_file)
                self._sessions[session_id] = session
                return session
            except Exception as e:
                logger.error(f"Error loading session {session_id}: {e}")
        
        return None
    
    def _load_all_sessions(self) -> None:
        """Load all sessions from disk."""
        if not self.storage_path.exists():
            return
        
        session_files = list(self.storage_path.glob("*.json"))
        logger.info(f"Loading {len(session_files)} existing sessions")
        
        for session_file in session_files:
            try:
                session = self._load_session(session_file)
                self._sessions[session.session_id] = session
            except Exception as e:
                logger.error(f"Error loading session from {session_file}: {e}")
    
    def _load_session(self, session_file: Path) -> ChatSession:
        """Load a session from JSON file."""
        with open(session_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return ChatSession.from_dict(data)
    
    def _save_session(self, session: ChatSession) -> None:
        """Save a session to JSON file."""
        session_file = self.storage_path / f"{session.session_id}.json"
        
        try:
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session.to_dict(), f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving session {session.session_id}: {e}")
    
    def get_recent_messages(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get recent messages from a session.
        
        Args:
            session_id: Session identifier
            limit: Number of recent messages to return
        
        Returns:
            List of message dictionaries
        """
        session = self._get_session(session_id)
        if not session:
            return []
        
        recent_messages = session.get_recent_messages(limit)
        return [msg.to_dict() for msg in recent_messages]


# Global chat manager instance
chat_manager = ChatManager()

