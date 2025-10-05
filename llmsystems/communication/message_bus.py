"""
Message Bus for routing messages between agents

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import asyncio
import logging
from typing import Dict, List, Optional, Set
from collections import defaultdict

from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.core.base_agent import BaseAgent

logger = logging.getLogger(__name__)


class MessageBus:
    """
    Central message routing system for multi-agent communication.

    The MessageBus handles:
    - Routing messages between agents
    - Broadcasting to multiple agents
    - Message logging and auditing
    - Handling message delivery failures
    - Request-reply pattern with correlation ID tracking
    """

    def __init__(self, enable_logging: bool = True):
        """
        Initialize the message bus

        Args:
            enable_logging: Whether to log all messages
        """
        self.agents: Dict[str, BaseAgent] = {}
        self.message_log: List[AgentMessage] = []
        self.enable_logging = enable_logging
        self.subscribers: Dict[str, Set[str]] = defaultdict(set)  # topic -> agent_ids
        self._running = False

        # Request-reply tracking
        self._reply_queues: Dict[str, asyncio.Queue] = {}  # message_id -> reply queue
        self._reply_tasks: Dict[str, asyncio.Task] = {}  # message_id -> monitoring task

        logger.info("Message bus initialized")

    def register_agent(self, agent: BaseAgent) -> None:
        """
        Register an agent with the message bus

        Args:
            agent: The agent to register
        """
        self.agents[agent.agent_id] = agent
        logger.info(f"Registered agent {agent.name} ({agent.agent_id})")

    def unregister_agent(self, agent_id: str) -> None:
        """
        Unregister an agent from the message bus

        Args:
            agent_id: ID of the agent to unregister
        """
        if agent_id in self.agents:
            agent = self.agents.pop(agent_id)
            logger.info(f"Unregistered agent {agent.name} ({agent_id})")

    def subscribe(self, agent_id: str, topic: str) -> None:
        """
        Subscribe an agent to a topic for broadcast messages

        Args:
            agent_id: ID of the agent
            topic: Topic to subscribe to
        """
        self.subscribers[topic].add(agent_id)
        logger.debug(f"Agent {agent_id} subscribed to topic {topic}")

    def unsubscribe(self, agent_id: str, topic: str) -> None:
        """
        Unsubscribe an agent from a topic

        Args:
            agent_id: ID of the agent
            topic: Topic to unsubscribe from
        """
        self.subscribers[topic].discard(agent_id)
        logger.debug(f"Agent {agent_id} unsubscribed from topic {topic}")

    async def send_message(self, message: AgentMessage) -> bool:
        """
        Send a message through the bus

        Args:
            message: The message to send

        Returns:
            True if message was delivered successfully
        """
        if self.enable_logging:
            self.message_log.append(message)

        logger.debug(
            f"Routing message from {message.sender} to {message.receiver} "
            f"(type: {message.message_type})"
        )

        # Check if this is a reply to a pending request
        reply_to_id = message.metadata.get("reply_to")
        if reply_to_id and reply_to_id in self._reply_queues:
            # Put the reply in the corresponding queue
            await self._reply_queues[reply_to_id].put(message)
            logger.debug(f"Queued reply for request {reply_to_id}")

        # Handle broadcast messages
        if message.receiver == "broadcast":
            return await self._broadcast(message)

        # Handle topic-based messages
        if message.receiver.startswith("topic:"):
            topic = message.receiver[6:]  # Remove "topic:" prefix
            return await self._send_to_topic(message, topic)

        # Direct message to specific agent
        if message.receiver in self.agents:
            agent = self.agents[message.receiver]
            await agent.receive_message(message)
            return True
        else:
            logger.warning(
                f"Agent {message.receiver} not found. Message not delivered."
            )
            return False

    async def _broadcast(self, message: AgentMessage) -> bool:
        """
        Broadcast a message to all agents

        Args:
            message: The message to broadcast

        Returns:
            True if at least one agent received the message
        """
        success = False
        for agent_id, agent in self.agents.items():
            if agent_id != message.sender:  # Don't send to sender
                await agent.receive_message(message)
                success = True

        logger.debug(f"Broadcast message from {message.sender} to all agents")
        return success

    async def _send_to_topic(self, message: AgentMessage, topic: str) -> bool:
        """
        Send message to all subscribers of a topic

        Args:
            message: The message to send
            topic: The topic

        Returns:
            True if at least one subscriber received the message
        """
        if topic not in self.subscribers:
            logger.warning(f"No subscribers for topic {topic}")
            return False

        success = False
        for agent_id in self.subscribers[topic]:
            if agent_id in self.agents and agent_id != message.sender:
                agent = self.agents[agent_id]
                await agent.receive_message(message)
                success = True

        logger.debug(
            f"Sent message to {len(self.subscribers[topic])} subscribers of topic {topic}"
        )
        return success

    async def request_reply(
        self,
        message: AgentMessage,
        timeout: float = 30.0
    ) -> Optional[AgentMessage]:
        """
        Send a message and wait for a reply with correlation ID tracking

        Args:
            message: The message to send (should have message_id set)
            timeout: Maximum time to wait for reply (seconds)

        Returns:
            The reply message or None if timeout

        Notes:
            - The reply should include metadata: {"reply_to": request_message_id}
            - This enables proper correlation between requests and replies
        """
        # Create a queue for this specific request
        reply_queue = asyncio.Queue(maxsize=1)
        self._reply_queues[message.message_id] = reply_queue

        try:
            # Send the message
            success = await self.send_message(message)

            if not success:
                logger.warning(
                    f"Failed to send request message {message.message_id}"
                )
                return None

            logger.debug(
                f"Sent request {message.message_id}, waiting for reply (timeout: {timeout}s)"
            )

            # Wait for reply with timeout
            try:
                reply = await asyncio.wait_for(reply_queue.get(), timeout=timeout)
                logger.debug(
                    f"Received reply for request {message.message_id} from {reply.sender}"
                )
                return reply

            except asyncio.TimeoutError:
                logger.warning(
                    f"Timeout ({timeout}s) waiting for reply to message {message.message_id}"
                )
                return None

        finally:
            # Clean up the reply queue
            if message.message_id in self._reply_queues:
                del self._reply_queues[message.message_id]
            if message.message_id in self._reply_tasks:
                task = self._reply_tasks.pop(message.message_id)
                if not task.done():
                    task.cancel()

    def get_message_history(
        self,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None
    ) -> List[AgentMessage]:
        """
        Get message history, optionally filtered

        Args:
            conversation_id: Filter by conversation ID
            agent_id: Filter by agent ID (sender or receiver)

        Returns:
            List of messages matching the filters
        """
        messages = self.message_log

        if conversation_id:
            messages = [m for m in messages if m.conversation_id == conversation_id]

        if agent_id:
            messages = [
                m for m in messages
                if m.sender == agent_id or m.receiver == agent_id
            ]

        return messages

    def clear_history(self) -> None:
        """Clear the message log"""
        self.message_log = []
        logger.info("Message history cleared")

    def get_stats(self) -> Dict[str, any]:
        """Get statistics about the message bus"""
        return {
            "num_agents": len(self.agents),
            "num_messages": len(self.message_log),
            "num_topics": len(self.subscribers),
            "agents": [agent.name for agent in self.agents.values()],
        }
