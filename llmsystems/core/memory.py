"""
Memory abstractions for agent systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    """A single entry in memory"""
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)
    embedding: Optional[List[float]] = None

    class Config:
        arbitrary_types_allowed = True


class BaseMemory(ABC):
    """Abstract base class for memory systems"""

    @abstractmethod
    async def add(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Add an entry to memory

        Args:
            content: The content to store
            metadata: Optional metadata about the entry

        Returns:
            ID of the stored entry
        """
        pass

    @abstractmethod
    async def query(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        Query memory for relevant entries

        Args:
            query: The query string
            top_k: Number of results to return
            filters: Optional filters to apply

        Returns:
            List of relevant memory entries
        """
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all memory"""
        pass


class ConversationMemory:
    """
    Simple conversation memory that maintains a buffer of recent messages.
    This is the short-term working memory for an agent.
    """

    def __init__(self, max_messages: int = 50):
        self.max_messages = max_messages
        self.messages: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the conversation history"""
        self.messages.append({"role": role, "content": content})

        # Keep only recent messages
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def get_messages(self) -> List[Dict[str, str]]:
        """Get all messages in the conversation"""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear conversation history"""
        self.messages = []

    def get_context(self, max_tokens: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get conversation context, optionally limited by token count

        Args:
            max_tokens: Maximum number of tokens (approximate)

        Returns:
            List of recent messages
        """
        if max_tokens is None:
            return self.get_messages()

        # Simple approximation: 4 chars per token
        messages = []
        total_chars = 0
        for msg in reversed(self.messages):
            msg_chars = len(msg["content"])
            if total_chars + msg_chars > max_tokens * 4:
                break
            messages.insert(0, msg)
            total_chars += msg_chars

        return messages
