"""
Base agent class providing core functionality for all agents

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import uuid
import logging

from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.core.memory import ConversationMemory


logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.

    Provides core functionality including:
    - Message handling
    - Memory management
    - LLM interaction
    - Tool usage
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        llm_provider: Optional[Any] = None,
        tools: Optional[List[Any]] = None,
        memory: Optional[ConversationMemory] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize base agent

        Args:
            agent_id: Unique identifier for the agent
            name: Human-readable name
            llm_provider: LLM provider instance
            tools: List of tools available to the agent
            memory: Memory system for the agent
            config: Additional configuration
        """
        self.agent_id = agent_id or str(uuid.uuid4())
        self.name = name or f"Agent-{self.agent_id[:8]}"
        self.llm_provider = llm_provider
        self.tools = tools or []
        self.memory = memory or ConversationMemory()
        self.config = config or {}

        # Message inbox
        self.inbox: asyncio.Queue = asyncio.Queue()

        # State
        self.is_running = False
        self.parent_id: Optional[str] = None

        logger.info(f"Initialized agent {self.name} ({self.agent_id})")

    @abstractmethod
    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Process an incoming message and return a response

        Args:
            message: The message to process

        Returns:
            Optional response message
        """
        pass

    async def receive_message(self, message: AgentMessage) -> None:
        """
        Receive a message and add it to the inbox

        Args:
            message: Message to receive
        """
        await self.inbox.put(message)
        logger.debug(f"Agent {self.name} received message from {message.sender}")

    async def send_message(
        self,
        receiver: str,
        content: Any,
        message_type: MessageType = MessageType.INFORM,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> AgentMessage:
        """
        Create and send a message

        Args:
            receiver: ID of the receiving agent
            content: Content to send
            message_type: Type of message
            conversation_id: Conversation ID
            **kwargs: Additional metadata

        Returns:
            The sent message
        """
        message = AgentMessage(
            sender=self.agent_id,
            receiver=receiver,
            conversation_id=conversation_id or str(uuid.uuid4()),
            message_type=message_type,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )

        logger.debug(f"Agent {self.name} sending message to {receiver}")
        return message

    async def run(self) -> None:
        """
        Main execution loop for the agent.
        Continuously processes messages from inbox.
        """
        self.is_running = True
        logger.info(f"Agent {self.name} starting execution loop")

        try:
            while self.is_running:
                try:
                    # Wait for message with timeout
                    message = await asyncio.wait_for(
                        self.inbox.get(),
                        timeout=1.0
                    )

                    # Process the message
                    response = await self.process_message(message)

                    # If there's a response, it will be handled by the message bus
                    if response:
                        logger.debug(f"Agent {self.name} generated response")

                except asyncio.TimeoutError:
                    # No message received, continue
                    continue
                except Exception as e:
                    logger.error(f"Error in agent {self.name}: {e}", exc_info=True)

        finally:
            self.is_running = False
            logger.info(f"Agent {self.name} stopped execution loop")

    async def stop(self) -> None:
        """Stop the agent's execution loop"""
        self.is_running = False
        logger.info(f"Agent {self.name} stopping")

    def add_tool(self, tool: Any) -> None:
        """Add a tool to the agent's toolbox"""
        self.tools.append(tool)
        logger.info(f"Added tool to agent {self.name}")

    def get_status(self) -> Dict[str, Any]:
        """Get agent status information"""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "is_running": self.is_running,
            "num_tools": len(self.tools),
            "parent_id": self.parent_id,
        }
