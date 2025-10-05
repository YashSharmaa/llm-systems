"""
Enhanced LangGraph integration for advanced workflow orchestration

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, List, Optional, TypedDict, Annotated
import operator

from llmsystems.core.base_agent import BaseAgent
from llmsystems.agents.worker_agent import WorkerAgent
from llmsystems.agents.coordinator_agent import CoordinatorAgent

logger = logging.getLogger(__name__)


try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolExecutor, ToolInvocation
    LANGGRAPH_AVAILABLE = True
except ImportError:
    logger.warning("LangGraph not available. Install with: pip install langgraph")
    LANGGRAPH_AVAILABLE = False


class AgentState(TypedDict):
    """
    State object for LangGraph workflows

    This defines the shared state that flows through the graph
    """
    messages: Annotated[List[Dict[str, Any]], operator.add]
    current_agent: str
    task: str
    results: Dict[str, Any]
    iteration: int
    max_iterations: int
    final_output: Optional[str]


class LangGraphWorkflow:
    """
    Enhanced LangGraph workflow for multi-agent orchestration

    Provides:
    - StateGraph-based agent coordination
    - Conditional routing
    - Cyclic workflows with iteration limits
    - Tool integration
    - Error handling and recovery
    """

    def __init__(
        self,
        agents: Dict[str, BaseAgent],
        entry_point: str,
        max_iterations: int = 10
    ):
        """
        Initialize LangGraph workflow

        Args:
            agents: Dictionary of agent_name -> agent_instance
            entry_point: Name of the entry agent
            max_iterations: Maximum workflow iterations
        """
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph is required for this feature")

        self.agents = agents
        self.entry_point = entry_point
        self.max_iterations = max_iterations

        # Build the graph
        self.graph = self._build_graph()

        logger.info(f"Initialized LangGraph workflow with {len(agents)} agents")

    def _build_graph(self) -> StateGraph:
        """
        Build the StateGraph for agent coordination

        Returns:
            Compiled StateGraph
        """
        # Create graph
        workflow = StateGraph(AgentState)

        # Add nodes for each agent
        for agent_name, agent in self.agents.items():
            workflow.add_node(agent_name, self._create_agent_node(agent))

        # Add routing logic
        workflow.add_node("router", self._router_node)

        # Set entry point
        workflow.set_entry_point(self.entry_point)

        # Add edges
        for agent_name in self.agents.keys():
            # After each agent, go to router to decide next step
            workflow.add_edge(agent_name, "router")

        # Router decides next agent or ends
        workflow.add_conditional_edges(
            "router",
            self._should_continue,
            {
                "continue": self.entry_point,  # Loop back if needed
                "end": END
            }
        )

        # Compile
        return workflow.compile()

    def _create_agent_node(self, agent: BaseAgent):
        """
        Create a node function for an agent

        Args:
            agent: Agent instance

        Returns:
            Node function
        """
        async def agent_node(state: AgentState) -> AgentState:
            """Process state through agent"""
            try:
                from llmsystems.core.message import AgentMessage, MessageType

                # Create message for agent
                task = state["task"]
                message = AgentMessage(
                    sender="workflow",
                    receiver=agent.agent_id,
                    conversation_id="workflow",
                    message_type=MessageType.REQUEST,
                    content=task
                )

                # Process
                response = await agent.process_message(message)

                # Update state
                result = response.content if response else "No response"

                return {
                    "messages": [{"role": agent.name, "content": result}],
                    "current_agent": agent.name,
                    "results": {agent.name: result},
                    "iteration": state.get("iteration", 0),
                    "max_iterations": state.get("max_iterations", self.max_iterations),
                    "task": state.get("task", ""),
                    "final_output": None
                }

            except Exception as e:
                logger.error(f"Error in agent node {agent.name}: {e}")
                return {
                    "messages": [{"role": "error", "content": str(e)}],
                    "current_agent": agent.name,
                    "results": {agent.name: f"Error: {e}"},
                    "iteration": state.get("iteration", 0),
                    "max_iterations": state.get("max_iterations", self.max_iterations),
                    "task": state.get("task", ""),
                    "final_output": None
                }

        return agent_node

    async def _router_node(self, state: AgentState) -> AgentState:
        """
        Router node to decide next step

        Args:
            state: Current state

        Returns:
            Updated state
        """
        iteration = state.get("iteration", 0) + 1

        # Check if we should end
        if iteration >= state.get("max_iterations", self.max_iterations):
            # Synthesize final output
            final_output = self._synthesize_results(state["results"])
            return {
                **state,
                "iteration": iteration,
                "final_output": final_output
            }

        # Continue processing
        return {
            **state,
            "iteration": iteration
        }

    def _should_continue(self, state: AgentState) -> str:
        """
        Decide whether to continue or end

        Args:
            state: Current state

        Returns:
            "continue" or "end"
        """
        if state.get("final_output"):
            return "end"

        if state.get("iteration", 0) >= state.get("max_iterations", self.max_iterations):
            return "end"

        # Check if task is complete (heuristic)
        results = state.get("results", {})
        if len(results) > 0:
            # Simple heuristic: if we have results, we can end
            return "end"

        return "continue"

    def _synthesize_results(self, results: Dict[str, Any]) -> str:
        """
        Synthesize final output from agent results

        Args:
            results: Dictionary of agent results

        Returns:
            Synthesized output
        """
        # Simple synthesis: combine all results
        output = []
        for agent_name, result in results.items():
            output.append(f"[{agent_name}]: {result}")

        return "\n\n".join(output)

    async def run(self, task: str) -> str:
        """
        Execute the workflow

        Args:
            task: Input task

        Returns:
            Final output
        """
        # Initialize state
        initial_state: AgentState = {
            "messages": [],
            "current_agent": self.entry_point,
            "task": task,
            "results": {},
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "final_output": None
        }

        # Run graph
        try:
            final_state = await self.graph.ainvoke(initial_state)

            # Extract final output
            final_output = final_state.get("final_output")
            if final_output:
                return final_output

            # Fallback: synthesize from results
            return self._synthesize_results(final_state.get("results", {}))

        except Exception as e:
            logger.error(f"Error running workflow: {e}")
            raise


class ReactWorkflow:
    """
    ReAct (Reasoning + Acting) workflow using LangGraph

    Implements the ReAct pattern where agents:
    1. Reason about the task
    2. Act (use tools or agents)
    3. Observe the results
    4. Repeat until done
    """

    def __init__(
        self,
        agent: BaseAgent,
        max_iterations: int = 5
    ):
        """
        Initialize ReAct workflow

        Args:
            agent: Main agent that will reason and act
            max_iterations: Maximum reasoning iterations
        """
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph is required for this feature")

        self.agent = agent
        self.max_iterations = max_iterations

        logger.info(f"Initialized ReAct workflow for agent {agent.name}")

    async def run(self, task: str) -> str:
        """
        Execute ReAct loop

        Args:
            task: Input task

        Returns:
            Final answer
        """
        from llmsystems.core.message import AgentMessage, MessageType

        # Initialize conversation
        messages = [
            {"role": "system", "content": self.agent.system_prompt if hasattr(self.agent, 'system_prompt') else "You are a helpful assistant."},
            {"role": "user", "content": task}
        ]

        for iteration in range(self.max_iterations):
            logger.debug(f"ReAct iteration {iteration + 1}")

            # Reasoning step
            message = AgentMessage(
                sender="user",
                receiver=self.agent.agent_id,
                conversation_id="react",
                message_type=MessageType.REQUEST,
                content=task if iteration == 0 else "Continue your reasoning."
            )

            response = await self.agent.process_message(message)

            if not response:
                break

            content = str(response.content)

            # Check if done
            if "Final Answer:" in content or "FINAL ANSWER:" in content:
                # Extract final answer
                for marker in ["Final Answer:", "FINAL ANSWER:"]:
                    if marker in content:
                        return content.split(marker)[-1].strip()

                return content

            # Check if agent wants to continue
            if "DONE" in content.upper() or "COMPLETE" in content.upper():
                return content

        # Max iterations reached
        return "Task completed (max iterations reached)"


def create_hierarchical_workflow(
    top_coordinator: CoordinatorAgent,
    max_iterations: int = 10
) -> LangGraphWorkflow:
    """
    Create a hierarchical workflow from a coordinator and its children

    Args:
        top_coordinator: Top-level coordinator agent
        max_iterations: Maximum workflow iterations

    Returns:
        LangGraph workflow
    """
    # Collect all agents in hierarchy
    agents = {}

    def collect_agents(agent: BaseAgent, prefix: str = ""):
        name = prefix + agent.name if prefix else agent.name
        agents[name] = agent

        if isinstance(agent, CoordinatorAgent):
            for child_id, child in agent.children.items():
                collect_agents(child, prefix=name + "_")

    collect_agents(top_coordinator)

    # Create workflow
    workflow = LangGraphWorkflow(
        agents=agents,
        entry_point=top_coordinator.name,
        max_iterations=max_iterations
    )

    return workflow
