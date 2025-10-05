"""
Configuration loader for multi-agent systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
import json
import os

from llmsystems.config.schemas import SystemConfig, AgentConfig, LLMConfig, ToolConfig
from llmsystems.orchestration.system_builder import SystemBuilder, MultiAgentSystem
from llmsystems.providers.azure_openai import AzureOpenAIProvider
from llmsystems.providers.openai_provider import OpenAIProvider
from llmsystems.providers.anthropic_provider import AnthropicProvider
from llmsystems.tools.web_search import WebSearchTool
from llmsystems.tools.calculator import CalculatorTool
from llmsystems.tools.code_executor import CodeExecutorTool

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> SystemConfig:
    """
    Load configuration from YAML or JSON file

    Args:
        config_path: Path to configuration file

    Returns:
        SystemConfig instance
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load file
    with open(path, 'r') as f:
        if path.suffix in ['.yaml', '.yml']:
            data = yaml.safe_load(f)
        elif path.suffix == '.json':
            data = json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    # Parse and validate
    config = SystemConfig(**data)
    logger.info(f"Loaded configuration from {config_path}")

    return config


def load_system(config_path: str) -> MultiAgentSystem:
    """
    Load a complete multi-agent system from configuration file

    Args:
        config_path: Path to configuration file

    Returns:
        MultiAgentSystem instance ready to use
    """
    config = load_config(config_path)

    logger.info(f"Building system: {config.name}")

    # Create LLM providers
    llm_providers = {}
    for name, llm_config in config.llm_providers.items():
        provider = _create_llm_provider(llm_config)
        llm_providers[name] = provider
        logger.info(f"Created LLM provider: {name} ({llm_config.type})")

    # Create tools
    tools = {}
    for name, tool_config in config.tools.items():
        tool = _create_tool(tool_config)
        tools[name] = tool
        logger.info(f"Created tool: {name} ({tool_config.type})")

    # Get default LLM provider
    default_llm = llm_providers.get("default") if llm_providers else None

    # Build system
    builder = SystemBuilder(default_llm_provider=default_llm)

    # Add agents
    for agent_config in config.agents:
        # Get LLM provider for this agent
        agent_llm = None
        if agent_config.llm and agent_config.llm in llm_providers:
            agent_llm = llm_providers[agent_config.llm]

        # Get tools for this agent
        agent_tools = []
        for tool_name in agent_config.tools:
            if tool_name in tools:
                agent_tools.append(tools[tool_name])

        # Add agent
        if agent_config.type == "worker":
            builder.add_worker(
                name=agent_config.name,
                role=agent_config.role or "worker",
                llm_provider=agent_llm,
                tools=agent_tools,
                system_prompt=agent_config.system_prompt,
            )
        elif agent_config.type == "coordinator":
            builder.add_coordinator(
                name=agent_config.name,
                children=agent_config.children,
                llm_provider=agent_llm,
                system_prompt=agent_config.system_prompt,
            )
        else:
            logger.warning(f"Unknown agent type: {agent_config.type}")

    # Build and return system
    system = builder.build(top_agent_name=config.top_agent)
    logger.info(f"System '{config.name}' built successfully")

    return system


def _create_llm_provider(config: LLMConfig):
    """
    Create LLM provider from configuration

    Args:
        config: LLM configuration

    Returns:
        LLM provider instance
    """
    if config.type == "azure_openai":
        return AzureOpenAIProvider(
            model=config.model,
            deployment=config.deployment or config.model,
            endpoint=config.endpoint,
            api_key=config.api_key,
            api_version=config.api_version or "2024-02-15-preview",
            **config.additional_params
        )

    elif config.type == "openai":
        return OpenAIProvider(
            model=config.model,
            api_key=config.api_key,
            **config.additional_params
        )

    elif config.type == "anthropic":
        return AnthropicProvider(
            model=config.model,
            api_key=config.api_key,
            **config.additional_params
        )

    else:
        raise ValueError(f"Unknown LLM provider type: {config.type}")


def _create_tool(config: ToolConfig):
    """
    Create tool from configuration

    Args:
        config: Tool configuration

    Returns:
        Tool instance
    """
    tool_type = config.type.lower()

    if tool_type in ["websearch", "web_search"]:
        return WebSearchTool(**config.params)

    elif tool_type == "calculator":
        return CalculatorTool()

    elif tool_type in ["pythonrepl", "code_executor"]:
        return CodeExecutorTool(**config.params)

    else:
        raise ValueError(f"Unknown tool type: {config.type}")
