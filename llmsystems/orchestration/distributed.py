"""
Distributed execution for multi-agent systems using Ray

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
import asyncio

logger = logging.getLogger(__name__)

try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    logger.warning("Ray not available. Install with: pip install ray")
    RAY_AVAILABLE = False


class DistributedAgentExecutor:
    """
    Distributed execution for agents across multiple processes/machines using Ray

    Features:
    - Parallel agent execution
    - Load balancing
    - Fault tolerance
    - Scalability across machines
    """

    def __init__(
        self,
        num_workers: Optional[int] = None,
        ray_address: Optional[str] = None
    ):
        """
        Initialize distributed executor

        Args:
            num_workers: Number of worker processes (None = auto)
            ray_address: Ray cluster address (None = local)
        """
        if not RAY_AVAILABLE:
            raise ImportError("Ray is required for distributed execution")

        # Initialize Ray
        if not ray.is_initialized():
            if ray_address:
                ray.init(address=ray_address)
            else:
                ray.init(num_cpus=num_workers)

        logger.info(f"Initialized DistributedAgentExecutor with Ray")

    async def execute_agents_parallel(
        self,
        agents: List[Any],
        tasks: List[str]
    ) -> List[str]:
        """
        Execute multiple agents in parallel

        Args:
            agents: List of agent instances
            tasks: List of tasks (one per agent)

        Returns:
            List of results
        """
        if len(agents) != len(tasks):
            raise ValueError("Number of agents must match number of tasks")

        # Create remote agents
        remote_agents = []
        for agent in agents:
            remote_agent = ray.remote(type(agent)).remote(
                **agent.__dict__
            )
            remote_agents.append(remote_agent)

        # Execute in parallel
        futures = []
        for remote_agent, task in zip(remote_agents, tasks):
            future = remote_agent.execute.remote(task)
            futures.append(future)

        # Wait for results
        results = await asyncio.gather(*[
            self._ray_get_async(f) for f in futures
        ])

        return results

    async def _ray_get_async(self, object_ref):
        """Async wrapper for ray.get"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, ray.get, object_ref)

    def map_reduce_agents(
        self,
        coordinator,
        workers: List[Any],
        task: str
    ) -> str:
        """
        Map-reduce pattern: coordinator distributes to workers, then aggregates

        Args:
            coordinator: Coordinator agent
            workers: List of worker agents
            task: Main task

        Returns:
            Final aggregated result
        """
        # Map phase: distribute subtasks
        @ray.remote
        def process_subtask(worker, subtask):
            return worker.execute(subtask)

        # Coordinator creates subtasks
        subtasks = coordinator.decompose_task(task, len(workers))

        # Execute workers in parallel
        futures = [
            process_subtask.remote(worker, subtask)
            for worker, subtask in zip(workers, subtasks)
        ]

        # Get results
        results = ray.get(futures)

        # Reduce phase: aggregate results
        final_result = coordinator.aggregate_results(results)

        return final_result

    def shutdown(self):
        """Shutdown Ray"""
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Shutdown Ray")


class RemoteAgent:
    """
    Wrapper for making agents Ray-compatible

    This class can be used to wrap any agent for distributed execution
    """

    def __init__(self, agent: Any):
        """
        Initialize remote agent wrapper

        Args:
            agent: Agent instance to wrap
        """
        self.agent = agent

    async def execute(self, task: str) -> str:
        """
        Execute task on this agent

        Args:
            task: Task description

        Returns:
            Result
        """
        from llmsystems.core.message import AgentMessage, MessageType

        message = AgentMessage(
            sender="remote",
            receiver=self.agent.agent_id,
            conversation_id="remote",
            message_type=MessageType.REQUEST,
            content=task
        )

        response = await self.agent.process_message(message)

        if response:
            return str(response.content)
        else:
            return "No response"


def create_distributed_system(
    agents: Dict[str, Any],
    num_workers: Optional[int] = None
) -> DistributedAgentExecutor:
    """
    Create a distributed multi-agent system

    Args:
        agents: Dictionary of agents
        num_workers: Number of worker processes

    Returns:
        Distributed executor
    """
    executor = DistributedAgentExecutor(num_workers=num_workers)

    # Register agents as Ray actors
    for name, agent in agents.items():
        remote_class = ray.remote(RemoteAgent)
        actor = remote_class.remote(agent)
        agents[name] = actor

    logger.info(f"Created distributed system with {len(agents)} agents")

    return executor
