"""
A2A (Agent2Agent) Protocol Implementation

Google's Agent2Agent protocol for inter-agent communication
Donated to Linux Foundation for industry standardization

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
import json
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import uuid

logger = logging.getLogger(__name__)


class A2AMessageType(str, Enum):
    """A2A Message types"""
    TASK = "task"
    MESSAGE = "message"
    ARTIFACT = "artifact"
    STATUS = "status"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


class A2ATaskStatus(str, Enum):
    """Task execution status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class A2AAgentCard:
    """
    Agent Card - describes an agent's capabilities

    Following A2A spec for agent discovery and interoperability
    """
    agent_id: str
    name: str
    version: str
    description: str
    capabilities: List[str] = field(default_factory=list)
    modalities: List[str] = field(default_factory=list)  # text, vision, audio, etc.
    endpoints: Dict[str, str] = field(default_factory=dict)
    protocols: List[str] = field(default_factory=list)  # a2a/1.0, mcp/1.0, etc.
    authentication: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = "1.0"

    def to_json(self) -> str:
        """Serialize to JSON"""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "A2AAgentCard":
        """Deserialize from JSON"""
        data = json.loads(json_str)
        return cls(**data)


@dataclass
class A2APart:
    """
    Content part (text, image, file, etc.)
    """
    type: str  # text, image, file, data, tool_call, tool_result
    content: Union[str, Dict[str, Any]]
    mime_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class A2ATask:
    """
    Task definition following A2A spec
    """
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    parts: List[A2APart] = field(default_factory=list)
    priority: str = "normal"  # low, normal, high, urgent
    deadline: Optional[datetime] = None
    dependencies: List[str] = field(default_factory=list)  # task_ids
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class A2AMessage:
    """
    A2A Protocol Message

    Standard message format for agent-to-agent communication
    """
    # Core fields
    protocol: str = "a2a/1.0"
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)

    # Sender/Receiver
    sender: Dict[str, str] = field(default_factory=dict)  # {"id": "...", "card": "url"}
    receiver: Dict[str, str] = field(default_factory=dict)  # {"id": "...", "card": "url"}

    # Message type and content
    message_type: A2AMessageType = A2AMessageType.MESSAGE
    content: Union[str, Dict[str, Any], List[A2APart]] = ""

    # Task-specific
    task: Optional[A2ATask] = None
    task_status: Optional[A2ATaskStatus] = None

    # Artifacts (results, files, data)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)

    # Metadata
    trace_id: Optional[str] = None
    reply_to: Optional[str] = None  # message_id being replied to
    priority: str = "normal"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = {}

        for key, value in asdict(self).items():
            if isinstance(value, datetime):
                result[key] = value.isoformat()
            elif isinstance(value, Enum):
                result[key] = value.value
            elif value is not None:
                result[key] = value

        return result

    def to_json(self) -> str:
        """Serialize to JSON"""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "A2AMessage":
        """Create from dictionary"""
        # Convert timestamp
        if "timestamp" in data and isinstance(data["timestamp"], str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])

        # Convert enums
        if "message_type" in data and isinstance(data["message_type"], str):
            data["message_type"] = A2AMessageType(data["message_type"])

        if "task_status" in data and isinstance(data["task_status"], str):
            data["task_status"] = A2ATaskStatus(data["task_status"])

        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> "A2AMessage":
        """Deserialize from JSON"""
        data = json.loads(json_str)
        return cls.from_dict(data)


class A2AProtocolHandler:
    """
    Handler for A2A protocol operations
    """

    def __init__(self, agent_card: A2AAgentCard):
        """
        Initialize A2A protocol handler

        Args:
            agent_card: This agent's card
        """
        self.agent_card = agent_card
        self.conversations: Dict[str, List[A2AMessage]] = {}
        self.tasks: Dict[str, A2ATask] = {}

        logger.info(f"Initialized A2A handler for agent: {agent_card.name}")

    def create_message(
        self,
        receiver_id: str,
        content: Union[str, Dict, List[A2APart]],
        message_type: A2AMessageType = A2AMessageType.MESSAGE,
        conversation_id: Optional[str] = None,
        task: Optional[A2ATask] = None,
        **kwargs
    ) -> A2AMessage:
        """
        Create a new A2A message

        Args:
            receiver_id: Receiver agent ID
            content: Message content
            message_type: Type of message
            conversation_id: Conversation to continue (or create new)
            task: Optional task definition
            **kwargs: Additional message fields

        Returns:
            A2A message
        """
        message = A2AMessage(
            sender={"id": self.agent_card.agent_id, "card": f"/agents/{self.agent_card.agent_id}/card"},
            receiver={"id": receiver_id, "card": f"/agents/{receiver_id}/card"},
            content=content,
            message_type=message_type,
            conversation_id=conversation_id or str(uuid.uuid4()),
            task=task,
            **kwargs
        )

        # Store in conversation history
        if message.conversation_id not in self.conversations:
            self.conversations[message.conversation_id] = []

        self.conversations[message.conversation_id].append(message)

        logger.debug(f"Created A2A message: {message.message_id}")
        return message

    def create_task_message(
        self,
        receiver_id: str,
        task_description: str,
        parts: Optional[List[A2APart]] = None,
        priority: str = "normal",
        **kwargs
    ) -> A2AMessage:
        """
        Create a task assignment message

        Args:
            receiver_id: Agent to assign task to
            task_description: Task description
            parts: Content parts for the task
            priority: Task priority
            **kwargs: Additional fields

        Returns:
            Task message
        """
        task = A2ATask(
            description=task_description,
            parts=parts or [],
            priority=priority
        )

        self.tasks[task.task_id] = task

        return self.create_message(
            receiver_id=receiver_id,
            content={"task_id": task.task_id, "description": task_description},
            message_type=A2AMessageType.TASK,
            task=task,
            **kwargs
        )

    def create_reply(
        self,
        original_message: A2AMessage,
        content: Union[str, Dict, List[A2APart]],
        artifacts: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> A2AMessage:
        """
        Create a reply to a message

        Args:
            original_message: Message being replied to
            content: Reply content
            artifacts: Optional result artifacts
            **kwargs: Additional fields

        Returns:
            Reply message
        """
        return self.create_message(
            receiver_id=original_message.sender["id"],
            content=content,
            conversation_id=original_message.conversation_id,
            reply_to=original_message.message_id,
            artifacts=artifacts or [],
            **kwargs
        )

    def create_status_update(
        self,
        receiver_id: str,
        task_id: str,
        status: A2ATaskStatus,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        **kwargs
    ) -> A2AMessage:
        """
        Create a task status update message

        Args:
            receiver_id: Agent to notify
            task_id: Task ID
            status: New status
            progress: Optional progress (0.0-1.0)
            message: Optional status message
            **kwargs: Additional fields

        Returns:
            Status message
        """
        content = {
            "task_id": task_id,
            "status": status.value,
            "progress": progress,
            "message": message
        }

        return self.create_message(
            receiver_id=receiver_id,
            content=content,
            message_type=A2AMessageType.STATUS,
            task_status=status,
            **kwargs
        )

    def get_conversation_history(self, conversation_id: str) -> List[A2AMessage]:
        """Get all messages in a conversation"""
        return self.conversations.get(conversation_id, [])

    def get_task(self, task_id: str) -> Optional[A2ATask]:
        """Get task by ID"""
        return self.tasks.get(task_id)


class A2ARegistry:
    """
    Registry for discovering agents via A2A
    """

    def __init__(self):
        """Initialize agent registry"""
        self.agents: Dict[str, A2AAgentCard] = {}
        logger.info("Initialized A2A agent registry")

    def register_agent(self, agent_card: A2AAgentCard) -> None:
        """
        Register an agent

        Args:
            agent_card: Agent's card
        """
        self.agents[agent_card.agent_id] = agent_card
        logger.info(f"Registered agent: {agent_card.name} ({agent_card.agent_id})")

    def unregister_agent(self, agent_id: str) -> None:
        """
        Unregister an agent

        Args:
            agent_id: Agent ID
        """
        if agent_id in self.agents:
            card = self.agents.pop(agent_id)
            logger.info(f"Unregistered agent: {card.name}")

    def find_agents(
        self,
        capability: Optional[str] = None,
        modality: Optional[str] = None,
        protocol: Optional[str] = None
    ) -> List[A2AAgentCard]:
        """
        Find agents matching criteria

        Args:
            capability: Required capability
            modality: Required modality
            protocol: Required protocol support

        Returns:
            List of matching agent cards
        """
        results = []

        for card in self.agents.values():
            if capability and capability not in card.capabilities:
                continue
            if modality and modality not in card.modalities:
                continue
            if protocol and protocol not in card.protocols:
                continue

            results.append(card)

        return results

    def get_agent_card(self, agent_id: str) -> Optional[A2AAgentCard]:
        """Get agent card by ID"""
        return self.agents.get(agent_id)

    def list_all_agents(self) -> List[A2AAgentCard]:
        """List all registered agents"""
        return list(self.agents.values())
