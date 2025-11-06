"""Pydantic models for rule objects with validation and serialization."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator
from datetime import datetime


class Rule(BaseModel):
    """Data model for a business rule with validation."""
    
    # Required fields
    rule_name: str = Field(..., description="Name of the rule", min_length=1, max_length=500)
    rule_text: str = Field(..., description="Description or text of the rule", min_length=1)
    applicable_versions: List[str] = Field(..., description="List of applicable versions", min_length=1)
    mand_ind: str = Field(..., description="Mandatory indicator (Y/N)", pattern="^[YN]$")
    phy_data_type: str = Field(..., description="Physical data type", min_length=1, max_length=100)
    response: Dict[str, Any] = Field(..., description="Response containing SQL or other data")
    
    # Optional fields
    valid_values: Optional[List[str]] = Field(default=None, description="List of valid values")
    mand_cond: Optional[str] = Field(default=None, description="Mandatory condition")
    
    # Additional metadata (optional)
    category: Optional[str] = Field(default=None, description="Rule category")
    priority: Optional[str] = Field(default=None, description="Rule priority")
    tags: Optional[List[str]] = Field(default=None, description="Tags for categorization")
    created_date: Optional[datetime] = Field(default=None, description="Creation date")
    updated_date: Optional[datetime] = Field(default=None, description="Last update date")
    
    @field_validator('rule_name')
    @classmethod
    def validate_rule_name(cls, v: str) -> str:
        """Validate rule name is not empty after stripping."""
        if not v or not v.strip():
            raise ValueError("rule_name cannot be empty or whitespace")
        return v.strip()
    
    @field_validator('rule_text')
    @classmethod
    def validate_rule_text(cls, v: str) -> str:
        """Validate rule text is not empty after stripping."""
        if not v or not v.strip():
            raise ValueError("rule_text cannot be empty or whitespace")
        return v.strip()
    
    @field_validator('applicable_versions')
    @classmethod
    def validate_versions(cls, v: List[str]) -> List[str]:
        """Validate versions list is not empty."""
        if not v or len(v) == 0:
            raise ValueError("applicable_versions cannot be empty")
        return [version.strip() for version in v if version.strip()]
    
    @field_validator('response')
    @classmethod
    def validate_response(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """Validate response contains at least SQL key."""
        if not isinstance(v, dict):
            raise ValueError("response must be a dictionary")
        if 'sql' not in v and 'SQL' not in v:
            # Check if any key contains 'sql' (case insensitive)
            if not any('sql' in str(k).lower() for k in v.keys()):
                raise ValueError("response must contain SQL or similar query data")
        return v
    
    def to_searchable_text(self) -> str:
        """Convert rule to searchable text for embedding."""
        parts = [
            f"Rule: {self.rule_name}",
            f"Description: {self.rule_text}",
        ]
        
        if self.valid_values:
            parts.append(f"Valid values: {', '.join(self.valid_values)}")
        
        if self.mand_cond:
            parts.append(f"Condition: {self.mand_cond}")
        
        if self.category:
            parts.append(f"Category: {self.category}")
        
        if self.tags:
            parts.append(f"Tags: {', '.join(self.tags)}")
        
        # Add SQL from response if available
        if self.response:
            sql_content = self.response.get('sql') or self.response.get('SQL') or str(self.response)
            if sql_content:
                parts.append(f"SQL: {sql_content}")
        
        return " ".join(parts)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize rule to dictionary."""
        data = self.model_dump()
        # Convert datetime objects to ISO format strings
        if data.get('created_date'):
            data['created_date'] = data['created_date'].isoformat()
        if data.get('updated_date'):
            data['updated_date'] = data['updated_date'].isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Rule':
        """Create Rule instance from dictionary."""
        # Handle datetime strings if present
        if isinstance(data.get('created_date'), str):
            data['created_date'] = datetime.fromisoformat(data['created_date'])
        if isinstance(data.get('updated_date'), str):
            data['updated_date'] = datetime.fromisoformat(data['updated_date'])
        return cls(**data)
    
    class Config:
        """Pydantic configuration."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
        str_strip_whitespace = True


class RetrievalResult(BaseModel):
    """Result from rule retrieval with relevance score."""
    
    rule: Rule
    score: float = Field(..., description="Relevance score (0-1)", ge=0.0, le=1.0)
    retrieval_method: str = Field(..., description="Method used for retrieval")
    
    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True


class ChatMessage(BaseModel):
    """Single message in a chat session."""
    
    role: str = Field(..., description="Message role: user, assistant, or system", pattern="^(user|assistant|system)$")
    content: str = Field(..., description="Message content", min_length=1)
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize message to dictionary."""
        data = self.model_dump()
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChatMessage':
        """Create ChatMessage from dictionary."""
        if isinstance(data.get('timestamp'), str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


class ChatSession(BaseModel):
    """Chat session with history and metadata."""
    
    session_id: str = Field(..., description="Unique session identifier")
    created_at: datetime = Field(default_factory=datetime.now, description="Session creation time")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update time")
    messages: List[ChatMessage] = Field(default_factory=list, description="Chat messages")
    title: Optional[str] = Field(default=None, description="Session title")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Session metadata")
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a message to the session."""
        message = ChatMessage(role=role, content=content, metadata=metadata)
        self.messages.append(message)
        self.updated_at = datetime.now()
    
    def get_recent_messages(self, limit: int = 10) -> List[ChatMessage]:
        """Get recent messages from the session."""
        return self.messages[-limit:] if len(self.messages) > limit else self.messages
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize session to dictionary."""
        data = self.model_dump()
        data['created_at'] = self.created_at.isoformat()
        data['updated_at'] = self.updated_at.isoformat()
        data['messages'] = [msg.to_dict() for msg in self.messages]
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChatSession':
        """Create ChatSession from dictionary."""
        if isinstance(data.get('created_at'), str):
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        if isinstance(data.get('updated_at'), str):
            data['updated_at'] = datetime.fromisoformat(data['updated_at'])
        if 'messages' in data:
            data['messages'] = [ChatMessage.from_dict(msg) for msg in data['messages']]
        return cls(**data)

