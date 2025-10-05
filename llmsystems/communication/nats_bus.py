"""
NATS Message Bus Adapter for Distributed Agent Communication

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT

Provides NATS/JetStream integration for:
- Low-latency pub/sub messaging
- Queue groups for load balancing
- At-least-once delivery with JetStream
- Replay capabilities
"""
import asyncio
import logging
import json
from typing import Any, Dict, List, Optional, Callable
from llmsystems.core.message import AgentMessage, MessageType

logger = logging.getLogger(__name__)

try:
    import nats
    from nats.aio.client import Client as NATS
    from nats.js import JetStreamContext
    NATS_AVAILABLE = True
except ImportError:
    NATS_AVAILABLE = False
    logger.warning("NATS not available. Install with: pip install nats-py")


class NATSMessageBus:
    """
    NATS-based message bus for distributed agent systems

    Features:
    - Pub/sub messaging
    - Queue groups for horizontal scaling
    - JetStream for persistence and replay
    - Subject-based routing
    """

    def __init__(
        self,
        servers: List[str] = None,
        name: str = "llm-systems",
        enable_jetstream: bool = True,
        **kwargs
    ):
        """
        Initialize NATS message bus

        Args:
            servers: List of NATS server URLs (default: ["nats://localhost:4222"])
            name: Client name
            enable_jetstream: Enable JetStream for persistence
            **kwargs: Additional NATS client options
        """
        if not NATS_AVAILABLE:
            raise ImportError("NATS package required. Install: pip install nats-py")

        self.servers = servers or ["nats://localhost:4222"]
        self.name = name
        self.enable_jetstream = enable_jetstream
        self.client_options = kwargs

        self.nc: Optional[NATS] = None
        self.js: Optional[JetStreamContext] = None
        self.subscriptions = {}
        self._connected = False

        logger.info(f"Initialized NATS bus: servers={self.servers}, jetstream={enable_jetstream}")

    async def connect(self):
        """Connect to NATS server"""
        if self._connected:
            return

        try:
            self.nc = await nats.connect(
                servers=self.servers,
                name=self.name,
                **self.client_options
            )

            if self.enable_jetstream:
                self.js = self.nc.jetstream()

            self._connected = True
            logger.info(f"Connected to NATS: {self.servers}")

        except Exception as e:
            logger.error(f"Failed to connect to NATS: {e}")
            raise

    async def disconnect(self):
        """Disconnect from NATS server"""
        if not self._connected:
            return

        try:
            # Unsubscribe all
            for sub in self.subscriptions.values():
                await sub.unsubscribe()

            await self.nc.close()
            self._connected = False
            logger.info("Disconnected from NATS")

        except Exception as e:
            logger.error(f"Error disconnecting from NATS: {e}")

    async def publish(
        self,
        subject: str,
        message: AgentMessage,
        stream: Optional[str] = None
    ) -> bool:
        """
        Publish a message to a subject

        Args:
            subject: NATS subject (e.g., "agents.system1.worker1")
            message: Message to publish
            stream: JetStream stream name (if using JetStream)

        Returns:
            True if published successfully
        """
        if not self._connected:
            await self.connect()

        try:
            # Serialize message
            payload = self._serialize_message(message)

            if self.enable_jetstream and stream:
                # Publish to JetStream for persistence
                ack = await self.js.publish(subject, payload.encode())
                logger.debug(f"Published to JetStream {subject}: seq={ack.seq}")
            else:
                # Publish to core NATS (fire-and-forget)
                await self.nc.publish(subject, payload.encode())
                logger.debug(f"Published to NATS {subject}")

            return True

        except Exception as e:
            logger.error(f"Error publishing to {subject}: {e}")
            return False

    async def subscribe(
        self,
        subject: str,
        handler: Callable,
        queue_group: Optional[str] = None,
        durable: Optional[str] = None
    ) -> str:
        """
        Subscribe to a subject

        Args:
            subject: NATS subject pattern (supports wildcards: *, >)
            handler: Async callback function(msg: AgentMessage)
            queue_group: Queue group name for load balancing
            durable: Durable consumer name (JetStream only)

        Returns:
            Subscription ID
        """
        if not self._connected:
            await self.connect()

        try:
            async def message_handler(msg):
                """Internal handler that deserializes and calls user handler"""
                try:
                    agent_msg = self._deserialize_message(msg.data.decode())
                    await handler(agent_msg)
                except Exception as e:
                    logger.error(f"Error in message handler: {e}")

            if self.enable_jetstream and durable:
                # JetStream durable consumer
                sub = await self.js.subscribe(
                    subject,
                    queue=queue_group,
                    durable=durable,
                    cb=message_handler
                )
            else:
                # Core NATS subscription
                sub = await self.nc.subscribe(
                    subject,
                    queue=queue_group,
                    cb=message_handler
                )

            sub_id = f"{subject}:{queue_group or 'default'}"
            self.subscriptions[sub_id] = sub

            logger.info(f"Subscribed to {subject} (queue={queue_group}, durable={durable})")
            return sub_id

        except Exception as e:
            logger.error(f"Error subscribing to {subject}: {e}")
            raise

    async def request(
        self,
        subject: str,
        message: AgentMessage,
        timeout: float = 5.0
    ) -> Optional[AgentMessage]:
        """
        Send a request and wait for response

        Args:
            subject: NATS subject
            message: Request message
            timeout: Timeout in seconds

        Returns:
            Response message or None if timeout
        """
        if not self._connected:
            await self.connect()

        try:
            payload = self._serialize_message(message)
            response = await self.nc.request(
                subject,
                payload.encode(),
                timeout=timeout
            )
            return self._deserialize_message(response.data.decode())

        except asyncio.TimeoutError:
            logger.warning(f"Request to {subject} timed out")
            return None
        except Exception as e:
            logger.error(f"Error in request to {subject}: {e}")
            return None

    async def unsubscribe(self, sub_id: str):
        """Unsubscribe from a subject"""
        if sub_id in self.subscriptions:
            await self.subscriptions[sub_id].unsubscribe()
            del self.subscriptions[sub_id]
            logger.info(f"Unsubscribed from {sub_id}")

    def _serialize_message(self, message: AgentMessage) -> str:
        """Serialize AgentMessage to JSON"""
        data = {
            "sender": message.sender,
            "receiver": message.receiver,
            "conversation_id": message.conversation_id,
            "message_type": str(message.message_type),
            "content": message.content,
            "metadata": message.metadata,
            "timestamp": message.timestamp.isoformat() if hasattr(message, 'timestamp') else None,
        }
        return json.dumps(data)

    def _deserialize_message(self, json_str: str) -> AgentMessage:
        """Deserialize JSON to AgentMessage"""
        data = json.loads(json_str)

        # Map message type string back to enum
        msg_type = MessageType.INFORM  # default
        if data.get("message_type"):
            type_str = data["message_type"].upper()
            for mt in MessageType:
                if mt.name == type_str or mt.value == type_str:
                    msg_type = mt
                    break

        return AgentMessage(
            sender=data["sender"],
            receiver=data["receiver"],
            conversation_id=data["conversation_id"],
            message_type=msg_type,
            content=data["content"],
            metadata=data.get("metadata", {})
        )

    @property
    def is_connected(self) -> bool:
        """Check if connected to NATS"""
        return self._connected

    async def create_stream(
        self,
        name: str,
        subjects: List[str],
        **kwargs
    ):
        """
        Create a JetStream stream

        Args:
            name: Stream name
            subjects: List of subjects for this stream
            **kwargs: Additional stream configuration
        """
        if not self.enable_jetstream:
            raise RuntimeError("JetStream not enabled")

        if not self._connected:
            await self.connect()

        try:
            stream_config = {
                "name": name,
                "subjects": subjects,
                **kwargs
            }
            await self.js.add_stream(**stream_config)
            logger.info(f"Created JetStream stream: {name}")

        except Exception as e:
            logger.error(f"Error creating stream {name}: {e}")
            raise


class NATSTopicRouter:
    """
    Helper for subject-based routing in NATS

    Maps agent IDs and message types to NATS subjects
    """

    @staticmethod
    def agent_subject(agent_id: str, system_id: Optional[str] = None) -> str:
        """
        Get subject for an agent

        Args:
            agent_id: Agent ID
            system_id: Optional system/namespace ID

        Returns:
            NATS subject (e.g., "agents.system1.worker1")
        """
        if system_id:
            return f"agents.{system_id}.{agent_id}"
        return f"agents.{agent_id}"

    @staticmethod
    def broadcast_subject(system_id: Optional[str] = None) -> str:
        """Get broadcast subject for a system"""
        if system_id:
            return f"agents.{system_id}.broadcast"
        return "agents.broadcast"

    @staticmethod
    def system_subject(system_id: str) -> str:
        """Get subject for all agents in a system"""
        return f"agents.{system_id}.>"

    @staticmethod
    def parse_subject(subject: str) -> Dict[str, str]:
        """
        Parse a NATS subject into components

        Args:
            subject: NATS subject

        Returns:
            Dict with 'namespace', 'system_id', 'agent_id'
        """
        parts = subject.split(".")
        result = {
            "namespace": parts[0] if len(parts) > 0 else None,
            "system_id": parts[1] if len(parts) > 1 else None,
            "agent_id": parts[2] if len(parts) > 2 else None,
        }
        return result
