"""
System Builder - high-level API for constructing multi-agent systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, List, Optional
import uuid

from llmsystems.core.base_agent import BaseAgent
from llmsystems.agents.worker_agent import WorkerAgent
from llmsystems.agents.coordinator_agent import CoordinatorAgent
from llmsystems.communication.message_bus import MessageBus
from llmsystems.memory.blackboard import Blackboard
from llmsystems.providers.base_provider import BaseLLMProvider
from llmsystems.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class SystemBuilder:
    """
    Fluent API for building multi-agent systems

    Example usage:
    ```python
    builder = SystemBuilder()
    builder.add_worker("Researcher", role="research", tools=[WebSearchTool()])
    builder.add_worker("Writer", role="writing")
    builder.add_coordinator("Manager", children=["Researcher", "Writer"])
    system = builder.build()
    ```
    """

    def __init__(
        self,
        default_llm_provider: Optional[BaseLLMProvider] = None,
        message_bus: Optional[MessageBus] = None,
        shared_memory: Optional[Blackboard] = None,
    ):
        """
        Initialize system builder

        Args:
            default_llm_provider: Default LLM provider for agents
            message_bus: Message bus for communication
            shared_memory: Shared blackboard for agents (creates new if not provided)
        """
        self.default_llm_provider = default_llm_provider
        self.message_bus = message_bus or MessageBus()

        # Registry of agents being built
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_specs: List[Dict[str, Any]] = []

        # Shared resources (use provided blackboard or create new one)
        self.global_blackboard = shared_memory or Blackboard()

        logger.info("Initialized SystemBuilder")

    def add_worker(
        self,
        name: str,
        role: str = "worker",
        llm_provider: Optional[BaseLLMProvider] = None,
        tools: Optional[List[BaseTool]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> "SystemBuilder":
        """
        Add a worker agent to the system

        Args:
            name: Agent name
            role: Agent role description
            llm_provider: LLM provider (uses default if not specified)
            tools: List of tools for the agent
            system_prompt: Custom system prompt
            **kwargs: Additional configuration

        Returns:
            Self for chaining
        """
        agent = WorkerAgent(
            name=name,
            role=role,
            llm_provider=llm_provider or self.default_llm_provider,
            tools=tools or [],
            system_prompt=system_prompt,
            **kwargs
        )

        self.agents[name] = agent
        self.message_bus.register_agent(agent)

        logger.info(f"Added worker agent: {name}")
        return self

    def add_coordinator(
        self,
        name: str,
        children: Optional[List[str]] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        blackboard: Optional[Blackboard] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> "SystemBuilder":
        """
        Add a coordinator agent to the system

        Args:
            name: Agent name
            children: List of child agent names
            llm_provider: LLM provider (uses default if not specified)
            blackboard: Blackboard for shared memory (uses global if not specified)
            system_prompt: Custom system prompt
            **kwargs: Additional configuration

        Returns:
            Self for chaining
        """
        # Resolve child agents
        child_agents = []
        if children:
            for child_name in children:
                if child_name in self.agents:
                    child_agents.append(self.agents[child_name])
                else:
                    logger.warning(f"Child agent '{child_name}' not found")

        agent = CoordinatorAgent(
            name=name,
            llm_provider=llm_provider or self.default_llm_provider,
            children=child_agents,
            blackboard=blackboard or self.global_blackboard,
            system_prompt=system_prompt,
            **kwargs
        )

        self.agents[name] = agent
        self.message_bus.register_agent(agent)

        logger.info(f"Added coordinator agent: {name} with {len(child_agents)} children")
        return self

    def add_custom_agent(
        self,
        name: str,
        agent: BaseAgent
    ) -> "SystemBuilder":
        """
        Add a custom agent instance

        Args:
            name: Agent name (key)
            agent: Agent instance

        Returns:
            Self for chaining
        """
        self.agents[name] = agent
        self.message_bus.register_agent(agent)

        logger.info(f"Added custom agent: {name}")
        return self

    def set_top_agent(self, name: str) -> "SystemBuilder":
        """
        Set which agent is the top-level coordinator

        Args:
            name: Name of the top agent

        Returns:
            Self for chaining
        """
        if name not in self.agents:
            raise ValueError(f"Agent '{name}' not found")

        self.top_agent_name = name
        logger.info(f"Set top agent: {name}")
        return self

    def build(self, top_agent_name: Optional[str] = None) -> "MultiAgentSystem":
        """
        Build and return the multi-agent system

        Args:
            top_agent_name: Name of the top-level agent (if not set earlier)

        Returns:
            MultiAgentSystem instance
        """
        if top_agent_name:
            self.top_agent_name = top_agent_name
        elif not hasattr(self, 'top_agent_name'):
            # Auto-detect: use the first coordinator, or first agent
            coordinators = [
                name for name, agent in self.agents.items()
                if isinstance(agent, CoordinatorAgent)
            ]
            if coordinators:
                self.top_agent_name = coordinators[0]
            elif self.agents:
                self.top_agent_name = list(self.agents.keys())[0]
            else:
                raise ValueError("No agents in system")

        top_agent = self.agents[self.top_agent_name]

        logger.info(
            f"Built multi-agent system with {len(self.agents)} agents, "
            f"top agent: {self.top_agent_name}"
        )

        return MultiAgentSystem(
            agents=self.agents,
            top_agent=top_agent,
            message_bus=self.message_bus,
            blackboard=self.global_blackboard,
        )


class MultiAgentSystem:
    """
    A complete multi-agent system ready to execute tasks
    """

    def __init__(
        self,
        agents: Dict[str, BaseAgent],
        top_agent: BaseAgent,
        message_bus: MessageBus,
        blackboard: Blackboard,
    ):
        """
        Initialize multi-agent system

        Args:
            agents: Dictionary of all agents
            top_agent: Top-level coordinator
            message_bus: Communication bus
            blackboard: Shared blackboard
        """
        self.agents = agents
        self.top_agent = top_agent
        self.message_bus = message_bus
        self.blackboard = blackboard

        logger.info("Multi-agent system initialized")

    async def run(self, task: str, conversation_id: Optional[str] = None) -> str:
        """
        Execute a task using the multi-agent system

        Args:
            task: Task description
            conversation_id: Optional conversation ID for tracking

        Returns:
            Result from the top agent
        """
        conversation_id = conversation_id or str(uuid.uuid4())

        logger.info(f"Running task on multi-agent system: {task[:100]}")

        # Create message for top agent
        from llmsystems.core.message import AgentMessage, MessageType

        message = AgentMessage(
            sender="user",
            receiver=self.top_agent.agent_id,
            conversation_id=conversation_id,
            message_type=MessageType.REQUEST,
            content=task
        )

        # Process the message
        response = await self.top_agent.process_message(message)

        if response:
            result = str(response.content)
            logger.info("Task completed successfully")
            return result
        else:
            logger.warning("No response from top agent")
            return "No response generated"

    def get_status(self) -> Dict[str, Any]:
        """Get system status"""
        return {
            "num_agents": len(self.agents),
            "agents": [agent.name for agent in self.agents.values()],
            "top_agent": self.top_agent.name,
            "blackboard_entries": len(self.blackboard.entries),
            "message_count": len(self.message_bus.message_log),
        }

    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """Get an agent by name"""
        return self.agents.get(name)
