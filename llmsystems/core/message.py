"""
Message protocol for agent communication following Agent Communication Protocol (ACP)

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field
import uuid


class MessageType(str, Enum):
    """Types of messages in the system"""
    USER_QUERY = "user_query"
    REQUEST = "request"
    INFORM = "inform"
    RESULT = "result"
    ERROR = "error"
    TOOL_REQUEST = "tool_request"
    TOOL_RESULT = "tool_result"
    BROADCAST = "broadcast"
    SYSTEM = "system"


class AgentMessage(BaseModel):
    """
    Standardized message format following Agent Communication Protocol (ACP).

    This message format enables interoperability between agents and provides
    a structured way to communicate across the multi-agent system.
    """
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = Field(..., description="ID or name of the sending agent")
    receiver: str = Field(..., description="ID or name of the receiving agent or 'broadcast'")
    conversation_id: str = Field(..., description="ID linking related messages in a conversation")
    message_type: MessageType = Field(default=MessageType.INFORM)
    content: Any = Field(..., description="Main content of the message")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        use_enum_values = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary"""
        return {
            "message_id": self.message_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "conversation_id": self.conversation_id,
            "message_type": self.message_type,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentMessage":
        """Create message from dictionary"""
        if isinstance(data.get("timestamp"), str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)

    def reply(
        self,
        content: Any,
        message_type: Optional[MessageType] = None,
        **kwargs
    ) -> "AgentMessage":
        """Create a reply to this message"""
        return AgentMessage(
            sender=self.receiver,
            receiver=self.sender,
            conversation_id=self.conversation_id,
            message_type=message_type or MessageType.RESULT,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )
