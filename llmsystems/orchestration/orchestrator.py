"""
Simple orchestrator for running multi-agent workflows

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, Optional

from llmsystems.orchestration.system_builder import MultiAgentSystem

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    High-level orchestrator for running multi-agent systems

    Provides a simple interface for executing tasks with minimal configuration
    """

    def __init__(self, system: MultiAgentSystem):
        """
        Initialize orchestrator

        Args:
            system: Multi-agent system to orchestrate
        """
        self.system = system
        logger.info("Orchestrator initialized")

    async def execute(self, task: str, **kwargs) -> str:
        """
        Execute a task

        Args:
            task: Task description
            **kwargs: Additional parameters

        Returns:
            Task result
        """
        return await self.system.run(task, **kwargs)

    def get_system_status(self) -> Dict[str, Any]:
        """Get system status"""
        return self.system.get_status()
