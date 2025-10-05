"""
LLM-Systems: A Hierarchical Multi-Agent LLM System Architecture

This package provides a comprehensive framework for building scalable,
hierarchical multi-agent systems powered by Large Language Models.

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
__version__ = "0.1.0"

from llmsystems.core.base_agent import BaseAgent
from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.agents.worker_agent import WorkerAgent
from llmsystems.agents.coordinator_agent import CoordinatorAgent
from llmsystems.orchestration.system_builder import SystemBuilder
from llmsystems.config.loader import load_system

__all__ = [
    "BaseAgent",
    "AgentMessage",
    "MessageType",
    "WorkerAgent",
    "CoordinatorAgent",
    "SystemBuilder",
    "load_system",
    "__version__",
]
