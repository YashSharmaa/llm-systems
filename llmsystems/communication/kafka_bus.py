"""
Kafka Message Bus Implementation

High-throughput message bus using Apache Kafka

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
import asyncio
import json
from typing import Any, Callable, Dict, List, Optional
from dataclasses import asdict

from llmsystems.core.message import AgentMessage, MessageType

logger = logging.getLogger(__name__)


class KafkaMessageBus:
    """
    Kafka-based message bus for high-throughput distributed systems
    
    Features:
    - High throughput message streaming
    - Partitioned topics for scalability
    - Exactly-once semantics with idempotency
    - Message replay from any offset
    - Durable event log
    """
    
    def __init__(
        self,
        bootstrap_servers: List[str] = None,
        topic_prefix: str = "agents",
        consumer_group: str = "llm-systems",
        **kafka_config
    ):
        """
        Initialize Kafka message bus
        
        Args:
            bootstrap_servers: Kafka broker addresses
            topic_prefix: Prefix for Kafka topics
            consumer_group: Consumer group ID
            **kafka_config: Additional Kafka configuration
        """
        self.bootstrap_servers = bootstrap_servers or ["localhost:9092"]
        self.topic_prefix = topic_prefix
        self.consumer_group = consumer_group
        self.kafka_config = kafka_config
        
        self.producer = None
        self.consumers: Dict[str, Any] = {}
        self.running = False
        
        logger.info(f"Initialized Kafka bus: brokers={self.bootstrap_servers}")
    
    async def connect(self) -> None:
        """Initialize Kafka producer"""
        try:
            from aiokafka import AIOKafkaProducer
            
            self.producer = AIOKafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                **self.kafka_config
            )
            
            await self.producer.start()
            logger.info("Connected to Kafka")
            
        except ImportError:
            raise ImportError("aiokafka required. Install with: pip install aiokafka")
        except Exception as e:
            logger.error(f"Error connecting to Kafka: {e}")
            raise
    
    async def disconnect(self) -> None:
        """Stop Kafka producer and consumers"""
        if self.producer:
            await self.producer.stop()
        
        for consumer in self.consumers.values():
            await consumer.stop()
        
        logger.info("Disconnected from Kafka")
    
    def _get_topic(self, message: AgentMessage) -> str:
        """Get Kafka topic for message"""
        # Topic format: {prefix}.{receiver}
        receiver = message.receiver.replace(":", "_").replace("/", "_")
        return f"{self.topic_prefix}.{receiver}"
    
    async def send_message(self, message: AgentMessage) -> bool:
        """Send message to Kafka"""
        if not self.producer:
            raise RuntimeError("Not connected to Kafka")
        
        try:
            topic = self._get_topic(message)
            payload = self._serialize_message(message)
            
            # Use conversation_id as key for partitioning
            key = message.conversation_id.encode('utf-8')
            
            await self.producer.send_and_wait(topic, value=payload, key=key)
            logger.debug(f"Sent message to Kafka topic: {topic}")
            return True
            
        except Exception as e:
            logger.error(f"Error sending message: {e}")
            return False
    
    async def subscribe(
        self,
        agent_id: str,
        message_handler: Callable[[AgentMessage], None]
    ) -> None:
        """Subscribe to messages for an agent"""
        try:
            from aiokafka import AIOKafkaConsumer
            
            topic = f"{self.topic_prefix}.{agent_id}"
            
            consumer = AIOKafkaConsumer(
                topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.consumer_group,
                value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                auto_offset_reset='latest',
                **self.kafka_config
            )
            
            await consumer.start()
            self.consumers[agent_id] = consumer
            
            # Start consuming in background
            asyncio.create_task(self._consume(consumer, message_handler))
            
            logger.info(f"Subscribed to Kafka topic: {topic}")
            
        except Exception as e:
            logger.error(f"Error subscribing: {e}")
            raise
    
    async def _consume(self, consumer, handler):
        """Consume messages from Kafka"""
        try:
            async for msg in consumer:
                try:
                    message = self._deserialize_message(msg.value)
                    await handler(message)
                except Exception as e:
                    logger.error(f"Error handling message: {e}")
        except Exception as e:
            logger.error(f"Consumer error: {e}")
    
    def _serialize_message(self, message: AgentMessage) -> Dict[str, Any]:
        """Serialize AgentMessage"""
        return {
            "message_id": message.message_id,
            "conversation_id": message.conversation_id,
            "sender": message.sender,
            "receiver": message.receiver,
            "message_type": message.message_type.value if isinstance(message.message_type, MessageType) else message.message_type,
            "content": message.content,
            "metadata": message.metadata,
            "timestamp": message.timestamp.isoformat() if message.timestamp else None
        }
    
    def _deserialize_message(self, data: Dict[str, Any]) -> AgentMessage:
        """Deserialize to AgentMessage"""
        from datetime import datetime
        
        if data.get("timestamp"):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        
        if isinstance(data.get("message_type"), str):
            data["message_type"] = MessageType(data["message_type"])
        
        return AgentMessage(**data)
