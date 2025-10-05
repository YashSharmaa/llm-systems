"""
High-level SDK for LLM-Systems

This module provides a simple, user-friendly interface for common use cases.

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import asyncio
from typing import Any, Dict, List, Optional

from llmsystems.orchestration.system_builder import SystemBuilder, MultiAgentSystem
from llmsystems.providers.openai_provider import OpenAIProvider
from llmsystems.providers.azure_openai import AzureOpenAIProvider
from llmsystems.tools.web_search import WebSearchTool
from llmsystems.tools.calculator import CalculatorTool
from llmsystems.config.loader import load_system as load_system_from_config


class LLMSystem:
    """
    High-level interface for creating and using multi-agent systems

    Example:
    ```python
    from llmsystems.sdk import LLMSystem

    # Create a simple system
    system = LLMSystem.create_simple(
        llm_api_key="your-key",
        tools=["calculator", "websearch"]
    )

    # Run a task
    result = system.run("Calculate 15% tip on $42.50")
    print(result)
    ```
    """

    def __init__(self, system: MultiAgentSystem):
        """
        Initialize with a MultiAgentSystem

        Args:
            system: The multi-agent system
        """
        self.system = system

    @classmethod
    def create_simple(
        cls,
        llm_provider: str = "openai",
        llm_api_key: Optional[str] = None,
        model: str = "gpt-4",
        tools: Optional[List[str]] = None,
        **kwargs
    ) -> "LLMSystem":
        """
        Create a simple single-agent system

        Args:
            llm_provider: Provider name ("openai", "azure", "anthropic")
            llm_api_key: API key
            model: Model name
            tools: List of tool names to include
            **kwargs: Additional provider parameters

        Returns:
            LLMSystem instance
        """
        # Create LLM provider
        if llm_provider == "openai":
            provider = OpenAIProvider(model=model, api_key=llm_api_key, **kwargs)
        elif llm_provider in ["azure", "azure_openai"]:
            provider = AzureOpenAIProvider(
                model=model,
                deployment=kwargs.get("deployment", model),
                api_key=llm_api_key,
                endpoint=kwargs.get("endpoint"),
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {llm_provider}")

        # Create tools
        tool_instances = []
        if tools:
            for tool_name in tools:
                if tool_name.lower() in ["calculator", "calc"]:
                    tool_instances.append(CalculatorTool())
                elif tool_name.lower() in ["websearch", "search"]:
                    tool_instances.append(WebSearchTool())

        # Build system
        builder = SystemBuilder(default_llm_provider=provider)
        builder.add_worker(
            name="Assistant",
            role="helpful assistant",
            tools=tool_instances
        )

        system = builder.build("Assistant")

        return cls(system)

    @classmethod
    def create_team(
        cls,
        team_config: Dict[str, Any],
        llm_provider: str = "openai",
        llm_api_key: Optional[str] = None,
        model: str = "gpt-4",
        **kwargs
    ) -> "LLMSystem":
        """
        Create a multi-agent team system

        Args:
            team_config: Dictionary with agent configurations
            llm_provider: Provider name
            llm_api_key: API key
            model: Model name
            **kwargs: Additional provider parameters

        Returns:
            LLMSystem instance

        Example:
        ```python
        team_config = {
            "coordinator": "Manager",
            "workers": [
                {"name": "Researcher", "role": "research", "tools": ["websearch"]},
                {"name": "Writer", "role": "writing", "tools": []},
            ]
        }
        system = LLMSystem.create_team(team_config, llm_api_key="...")
        ```
        """
        # Create LLM provider
        if llm_provider == "openai":
            provider = OpenAIProvider(model=model, api_key=llm_api_key, **kwargs)
        elif llm_provider in ["azure", "azure_openai"]:
            provider = AzureOpenAIProvider(
                model=model,
                deployment=kwargs.get("deployment", model),
                api_key=llm_api_key,
                endpoint=kwargs.get("endpoint"),
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {llm_provider}")

        # Build system
        builder = SystemBuilder(default_llm_provider=provider)

        # Add workers
        worker_names = []
        for worker in team_config.get("workers", []):
            # Create tools
            tool_instances = []
            for tool_name in worker.get("tools", []):
                if tool_name.lower() in ["calculator", "calc"]:
                    tool_instances.append(CalculatorTool())
                elif tool_name.lower() in ["websearch", "search"]:
                    tool_instances.append(WebSearchTool())

            builder.add_worker(
                name=worker["name"],
                role=worker.get("role", "worker"),
                tools=tool_instances
            )
            worker_names.append(worker["name"])

        # Add coordinator
        coordinator_name = team_config.get("coordinator", "Coordinator")
        builder.add_coordinator(
            name=coordinator_name,
            children=worker_names
        )

        system = builder.build(coordinator_name)

        return cls(system)

    @classmethod
    def from_config(cls, config_path: str) -> "LLMSystem":
        """
        Load system from configuration file

        Args:
            config_path: Path to YAML/JSON config

        Returns:
            LLMSystem instance
        """
        system = load_system_from_config(config_path)
        return cls(system)

    def run(self, task: str) -> str:
        """
        Run a task synchronously

        Args:
            task: Task description

        Returns:
            Result string
        """
        return asyncio.run(self.system.run(task))

    async def run_async(self, task: str) -> str:
        """
        Run a task asynchronously

        Args:
            task: Task description

        Returns:
            Result string
        """
        return await self.system.run(task)

    def get_status(self) -> Dict[str, Any]:
        """Get system status"""
        return self.system.get_status()
