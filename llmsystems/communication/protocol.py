"""
Communication protocol helpers and utilities

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from typing import Any, Dict, Optional
from llmsystems.core.message import AgentMessage, MessageType


class CommunicationProtocol:
    """
    Helper class for creating standardized messages following ACP
    """

    @staticmethod
    def create_request(
        sender: str,
        receiver: str,
        content: Any,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create a request message"""
        return AgentMessage(
            sender=sender,
            receiver=receiver,
            conversation_id=conversation_id,
            message_type=MessageType.REQUEST,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )

    @staticmethod
    def create_inform(
        sender: str,
        receiver: str,
        content: Any,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create an inform message"""
        return AgentMessage(
            sender=sender,
            receiver=receiver,
            conversation_id=conversation_id,
            message_type=MessageType.INFORM,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )

    @staticmethod
    def create_result(
        sender: str,
        receiver: str,
        content: Any,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create a result message"""
        return AgentMessage(
            sender=sender,
            receiver=receiver,
            conversation_id=conversation_id,
            message_type=MessageType.RESULT,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )

    @staticmethod
    def create_error(
        sender: str,
        receiver: str,
        error: str,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create an error message"""
        return AgentMessage(
            sender=sender,
            receiver=receiver,
            conversation_id=conversation_id,
            message_type=MessageType.ERROR,
            content={"error": error},
            metadata=kwargs.get("metadata", {}),
        )

    @staticmethod
    def create_broadcast(
        sender: str,
        content: Any,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create a broadcast message"""
        return AgentMessage(
            sender=sender,
            receiver="broadcast",
            conversation_id=conversation_id,
            message_type=MessageType.BROADCAST,
            content=content,
            metadata=kwargs.get("metadata", {}),
        )

    @staticmethod
    def create_tool_request(
        sender: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create a tool request message"""
        return AgentMessage(
            sender=sender,
            receiver=f"tool:{tool_name}",
            conversation_id=conversation_id,
            message_type=MessageType.TOOL_REQUEST,
            content=tool_input,
            metadata={**kwargs.get("metadata", {}), "tool_name": tool_name},
        )

    @staticmethod
    def create_tool_result(
        tool_name: str,
        receiver: str,
        result: Any,
        conversation_id: str,
        **kwargs
    ) -> AgentMessage:
        """Create a tool result message"""
        return AgentMessage(
            sender=f"tool:{tool_name}",
            receiver=receiver,
            conversation_id=conversation_id,
            message_type=MessageType.TOOL_RESULT,
            content=result,
            metadata=kwargs.get("metadata", {}),
        )
