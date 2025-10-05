"""
Communication infrastructure for multi-agent systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from llmsystems.communication.message_bus import MessageBus
from llmsystems.communication.protocol import CommunicationProtocol

__all__ = ["MessageBus", "CommunicationProtocol"]
