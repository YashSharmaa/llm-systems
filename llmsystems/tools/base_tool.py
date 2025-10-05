"""
Base tool interface for agent actions

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import logging

logger = logging.getLogger(__name__)


class ToolParameter(BaseModel):
    """Parameter definition for a tool"""
    name: str
    type: str = "string"  # string, number, boolean, object, array
    description: str = ""
    required: bool = True
    default: Optional[Any] = None


class BaseTool(ABC):
    """
    Abstract base class for tools that agents can use.

    Tools extend agent capabilities by allowing them to:
    - Search the web
    - Execute code
    - Query databases
    - Send notifications
    - Interact with APIs
    - And more...
    """

    def __init__(self, name: str, description: str):
        """
        Initialize tool

        Args:
            name: Tool name
            description: Description of what the tool does
        """
        self.name = name
        self.description = description
        logger.debug(f"Initialized tool: {name}")

    @abstractmethod
    async def run(self, input_data: Any, **kwargs) -> Any:
        """
        Execute the tool

        Args:
            input_data: Input for the tool
            **kwargs: Additional parameters

        Returns:
            Tool execution result
        """
        pass

    def get_function_schema(self) -> Dict[str, Any]:
        """
        Get OpenAI function schema for this tool

        Returns:
            Function schema dictionary
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.get_parameters_schema(),
        }

    def get_parameters_schema(self) -> Dict[str, Any]:
        """
        Get parameters schema for the tool.
        Override this to define tool-specific parameters.

        Returns:
            JSON schema for parameters
        """
        return {
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "Input for the tool"
                }
            },
            "required": ["input"]
        }

    async def validate_input(self, input_data: Any) -> bool:
        """
        Validate input before execution

        Args:
            input_data: Input to validate

        Returns:
            True if valid
        """
        # Override for custom validation
        return True

    def __str__(self) -> str:
        return f"{self.name}: {self.description}"
