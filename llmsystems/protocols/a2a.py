"""
Agent-to-Agent (A2A) Protocol Implementation

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT

Based on Google's A2A protocol specification donated to Linux Foundation.
Enables interoperability between different agent systems.
"""
import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
from enum import Enum


class MessageType(str, Enum):
    """A2A message types"""
    TASK = "task"
    MESSAGE = "message"
    ARTIFACT = "artifact"
    ERROR = "error"
    STATUS = "status"
    HEARTBEAT = "heartbeat"


class AgentCard(BaseModel):
    """
    Agent Card - metadata about an agent following A2A spec

    Provides discovery and capability information for agents
    """
    id: str = Field(..., description="Unique agent identifier")
    name: str = Field(..., description="Human-readable agent name")
    version: str = Field(default="1.0.0", description="Agent version")
    description: Optional[str] = Field(None, description="Agent description")
    endpoint: Optional[str] = Field(None, description="Agent endpoint URL")
    capabilities: List[str] = Field(default_factory=list, description="Agent capabilities")
    modalities: List[str] = Field(default_factory=list, description="Supported modalities (text, image, audio)")
    schema_version: str = Field(default="a2a/1.0", description="A2A protocol version")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class A2AMessage(BaseModel):
    """
    A2A Protocol Message Format

    Standardized message structure for agent-to-agent communication
    """
    protocol: str = Field(default="a2a/1.0", description="Protocol version")
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique message ID")
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Trace ID for tracking")
    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Conversation ID")

    # Sender and receiver
    sender: Dict[str, Any] = Field(..., description="Sender information (id, card URL)")
    receiver: Dict[str, Any] = Field(..., description="Receiver information (id, card URL)")

    # Message type and content
    message_type: MessageType = Field(..., description="Type of message")
    content: Dict[str, Any] = Field(..., description="Message content")

    # Artifacts (files, data, etc.)
    artifacts: List[Dict[str, Any]] = Field(default_factory=list, description="Attached artifacts")

    # Metadata and timing
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat(), description="Timestamp")
    deadline: Optional[str] = Field(None, description="Deadline for response")
    priority: str = Field(default="normal", description="Message priority (low, normal, high)")


class A2AProtocol:
    """
    A2A Protocol Handler

    Provides utilities for creating and parsing A2A messages
    """

    @staticmethod
    def create_agent_card(
        agent_id: str,
        name: str,
        version: str = "1.0.0",
        description: Optional[str] = None,
        endpoint: Optional[str] = None,
        capabilities: Optional[List[str]] = None,
        modalities: Optional[List[str]] = None,
        **metadata
    ) -> AgentCard:
        """Create an agent card"""
        return AgentCard(
            id=agent_id,
            name=name,
            version=version,
            description=description,
            endpoint=endpoint,
            capabilities=capabilities or [],
            modalities=modalities or ["text"],
            metadata=metadata
        )

    @staticmethod
    def create_message(
        sender_id: str,
        receiver_id: str,
        message_type: MessageType,
        content: Dict[str, Any],
        sender_card: Optional[str] = None,
        receiver_card: Optional[str] = None,
        conversation_id: Optional[str] = None,
        artifacts: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> A2AMessage:
        """
        Create an A2A message

        Args:
            sender_id: Sender agent ID
            receiver_id: Receiver agent ID
            message_type: Type of message
            content: Message content
            sender_card: URL to sender's agent card
            receiver_card: URL to receiver's agent card
            conversation_id: Conversation ID (auto-generated if None)
            artifacts: List of artifacts
            **kwargs: Additional metadata

        Returns:
            A2AMessage instance
        """
        return A2AMessage(
            sender={"id": sender_id, "card": sender_card},
            receiver={"id": receiver_id, "card": receiver_card},
            message_type=message_type,
            content=content,
            conversation_id=conversation_id or str(uuid.uuid4()),
            artifacts=artifacts or [],
            metadata=kwargs
        )

    @staticmethod
    def create_task_message(
        sender_id: str,
        receiver_id: str,
        task_description: str,
        task_type: str = "general",
        parameters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> A2AMessage:
        """Create a task request message"""
        content = {
            "task_type": task_type,
            "description": task_description,
            "parameters": parameters or {}
        }
        return A2AProtocol.create_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=MessageType.TASK,
            content=content,
            **kwargs
        )

    @staticmethod
    def create_artifact_message(
        sender_id: str,
        receiver_id: str,
        artifacts: List[Dict[str, Any]],
        description: Optional[str] = None,
        **kwargs
    ) -> A2AMessage:
        """Create an artifact delivery message"""
        content = {
            "description": description or "Artifact delivery",
            "artifact_count": len(artifacts)
        }
        return A2AProtocol.create_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=MessageType.ARTIFACT,
            content=content,
            artifacts=artifacts,
            **kwargs
        )

    @staticmethod
    def create_error_message(
        sender_id: str,
        receiver_id: str,
        error_code: str,
        error_message: str,
        **kwargs
    ) -> A2AMessage:
        """Create an error message"""
        content = {
            "error_code": error_code,
            "error_message": error_message
        }
        return A2AProtocol.create_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=MessageType.ERROR,
            content=content,
            **kwargs
        )

    @staticmethod
    def serialize(message: A2AMessage) -> str:
        """Serialize A2A message to JSON string"""
        return message.model_dump_json()

    @staticmethod
    def deserialize(json_str: str) -> A2AMessage:
        """Deserialize A2A message from JSON string"""
        return A2AMessage.model_validate_json(json_str)

    @staticmethod
    def to_dict(message: A2AMessage) -> Dict[str, Any]:
        """Convert A2A message to dictionary"""
        return message.model_dump()

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> A2AMessage:
        """Create A2A message from dictionary"""
        return A2AMessage.model_validate(data)


class A2AAdapter:
    """
    Adapter to convert between LLM-Systems internal messages and A2A format
    """

    def __init__(self, agent_id: str, agent_card: AgentCard):
        """
        Initialize A2A adapter

        Args:
            agent_id: This agent's ID
            agent_card: This agent's card
        """
        self.agent_id = agent_id
        self.agent_card = agent_card

    def to_a2a(self, internal_message: Any) -> A2AMessage:
        """
        Convert internal LLM-Systems message to A2A format

        Args:
            internal_message: Internal message object

        Returns:
            A2AMessage
        """
        # Extract fields from internal message
        sender_id = getattr(internal_message, 'sender', self.agent_id)
        receiver_id = getattr(internal_message, 'receiver', 'unknown')
        content_text = getattr(internal_message, 'content', '')
        conversation_id = getattr(internal_message, 'conversation_id', None)

        # Determine message type
        msg_type = MessageType.MESSAGE
        if hasattr(internal_message, 'message_type'):
            type_str = str(internal_message.message_type).lower()
            if 'task' in type_str or 'request' in type_str:
                msg_type = MessageType.TASK
            elif 'error' in type_str:
                msg_type = MessageType.ERROR

        # Create A2A message
        content = {
            "type": "text",
            "value": content_text
        }

        return A2AProtocol.create_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=msg_type,
            content=content,
            conversation_id=conversation_id
        )

    def from_a2a(self, a2a_message: A2AMessage) -> Dict[str, Any]:
        """
        Convert A2A message to internal LLM-Systems format

        Args:
            a2a_message: A2A message

        Returns:
            Dictionary with internal message format
        """
        from llmsystems.core.message import AgentMessage, MessageType as InternalMessageType

        # Map A2A message type to internal
        type_mapping = {
            MessageType.TASK: InternalMessageType.REQUEST,
            MessageType.MESSAGE: InternalMessageType.INFORM,
            MessageType.ERROR: InternalMessageType.ERROR,
            MessageType.ARTIFACT: InternalMessageType.RESULT,
        }

        internal_type = type_mapping.get(a2a_message.message_type, InternalMessageType.INFORM)

        # Extract content
        content_value = a2a_message.content.get("value", "")
        if not content_value and "description" in a2a_message.content:
            content_value = a2a_message.content["description"]

        # Create internal message
        return {
            "sender": a2a_message.sender["id"],
            "receiver": a2a_message.receiver["id"],
            "conversation_id": a2a_message.conversation_id,
            "message_type": internal_type,
            "content": content_value,
            "metadata": {
                "a2a_message_id": a2a_message.message_id,
                "a2a_trace_id": a2a_message.trace_id,
                "timestamp": a2a_message.timestamp,
                **a2a_message.metadata
            }
        }
