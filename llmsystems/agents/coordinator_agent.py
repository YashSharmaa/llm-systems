"""
CoordinatorAgent - an agent that orchestrates other agents

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
import asyncio
import json
from typing import Any, Dict, List, Optional, Set
import uuid

from llmsystems.core.base_agent import BaseAgent
from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.providers.base_provider import BaseLLMProvider
from llmsystems.memory.blackboard import Blackboard

logger = logging.getLogger(__name__)


class CoordinatorAgent(BaseAgent):
    """
    A coordinator agent that manages and orchestrates other agents.

    Coordinator agents are internal nodes in the hierarchy that:
    - Break down complex tasks into subtasks
    - Delegate subtasks to child agents
    - Aggregate results from multiple agents
    - Maintain shared context via blackboard
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        children: Optional[List[BaseAgent]] = None,
        blackboard: Optional[Blackboard] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize coordinator agent

        Args:
            agent_id: Unique identifier
            name: Human-readable name
            llm_provider: LLM provider for planning
            children: List of child agents to coordinate
            blackboard: Shared memory blackboard
            system_prompt: System prompt for planning
            **kwargs: Additional configuration
        """
        super().__init__(
            agent_id=agent_id,
            name=name,
            llm_provider=llm_provider,
            **kwargs
        )

        self.children: Dict[str, BaseAgent] = {}
        if children:
            for child in children:
                self.add_child(child)

        self.blackboard = blackboard or Blackboard()
        self.system_prompt = system_prompt or self._default_system_prompt()

        # Track active tasks
        self.active_tasks: Dict[str, Dict[str, Any]] = {}

        logger.info(
            f"Initialized CoordinatorAgent '{self.name}' with "
            f"{len(self.children)} children"
        )

    def _default_system_prompt(self) -> str:
        """Generate default system prompt for coordinator"""
        child_descriptions = ""
        if self.children:
            child_descriptions = "\n\nAvailable agents:\n"
            for child in self.children.values():
                child_descriptions += f"- {child.name}: {getattr(child, 'role', 'general agent')}\n"

        return f"""You are a coordinator agent responsible for managing a team of AI agents to solve complex tasks.

Your responsibilities:
- Analyze incoming tasks and break them down into subtasks
- Delegate subtasks to the most appropriate agents
- Monitor progress and handle any issues
- Aggregate results from multiple agents
- Ensure high-quality final output
{child_descriptions}

When planning, consider:
1. Which agents are best suited for which subtasks
2. Whether subtasks can be done in parallel or must be sequential
3. How to combine results effectively
4. What information needs to be shared between agents

Provide your plan in this format:
Plan:
1. [Subtask 1] -> [Agent name]
2. [Subtask 2] -> [Agent name]
...

Then I will execute the plan and provide you with results to synthesize.
"""

    def add_child(self, agent: BaseAgent) -> None:
        """
        Add a child agent to coordinate

        Args:
            agent: The agent to add
        """
        self.children[agent.agent_id] = agent
        agent.parent_id = self.agent_id
        logger.info(f"Added child agent {agent.name} to coordinator {self.name}")

    def remove_child(self, agent_id: str) -> None:
        """
        Remove a child agent

        Args:
            agent_id: ID of the agent to remove
        """
        if agent_id in self.children:
            child = self.children.pop(agent_id)
            child.parent_id = None
            logger.info(f"Removed child agent {child.name} from coordinator {self.name}")

    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Process an incoming message

        Args:
            message: The message to process

        Returns:
            Response message if applicable
        """
        logger.debug(
            f"CoordinatorAgent {self.name} processing message type {message.message_type}"
        )

        try:
            if message.message_type == MessageType.REQUEST:
                # This is a task to coordinate
                result = await self._coordinate_task(message.content, message.conversation_id)

                return message.reply(
                    content=result,
                    message_type=MessageType.RESULT
                )

            elif message.message_type == MessageType.RESULT:
                # Result from a child agent
                return await self._handle_child_result(message)

            else:
                logger.warning(
                    f"CoordinatorAgent {self.name} received unexpected message type: "
                    f"{message.message_type}"
                )
                return None

        except Exception as e:
            logger.error(
                f"Error processing message in coordinator {self.name}: {e}",
                exc_info=True
            )
            return message.reply(
                content={"error": str(e)},
                message_type=MessageType.ERROR
            )

    async def _coordinate_task(
        self,
        task: str,
        conversation_id: str
    ) -> str:
        """
        Coordinate execution of a complex task

        Args:
            task: The task description
            conversation_id: Conversation ID for tracking

        Returns:
            Final aggregated result
        """
        if not self.children:
            logger.warning(f"Coordinator {self.name} has no children, executing directly")
            if self.llm_provider:
                response = await self.llm_provider.generate_text(task)
                return response
            else:
                return "Error: No children and no LLM provider configured"

        # Post task to blackboard
        await self.blackboard.post(
            author=self.agent_id,
            content=f"New task: {task}",
            entry_type="task",
            tags={"main_task"}
        )

        # Step 1: Plan the task breakdown
        plan = await self._create_plan(task)
        logger.info(f"Coordinator {self.name} created plan with {len(plan)} subtasks")

        # Post plan to blackboard
        await self.blackboard.post(
            author=self.agent_id,
            content=f"Plan: {json.dumps(plan, indent=2)}",
            entry_type="plan",
            tags={"plan"}
        )

        # Step 2: Execute subtasks
        results = await self._execute_plan(plan, conversation_id)

        # Post results to blackboard
        await self.blackboard.post(
            author=self.agent_id,
            content=f"Subtask results: {json.dumps(results, indent=2)}",
            entry_type="results",
            tags={"results"}
        )

        # Step 3: Synthesize final result
        final_result = await self._synthesize_results(task, plan, results)

        # Post final result to blackboard
        await self.blackboard.post(
            author=self.agent_id,
            content=f"Final result: {final_result}",
            entry_type="final_result",
            tags={"final"}
        )

        return final_result

    async def _create_plan(self, task: str) -> List[Dict[str, Any]]:
        """
        Create a plan for executing the task

        Args:
            task: The task description

        Returns:
            List of subtask dictionaries
        """
        if not self.llm_provider:
            # Simple fallback: distribute to all children
            logger.warning("No LLM for planning, using simple distribution")
            plan = []
            for child in self.children.values():
                plan.append({
                    "subtask": task,
                    "agent_id": child.agent_id,
                    "agent_name": child.name
                })
            return plan

        # Use LLM to create a plan
        logger.info(f"Coordinator {self.name} creating plan for task: '{task[:100]}...'")
        logger.info(f"Available children: {[c.name for c in self.children.values()]}")

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Create a plan to accomplish this task:\n{task}"}
        ]

        logger.info("Requesting plan from LLM...")
        response = await self.llm_provider.generate_chat(messages=messages)
        plan_text = response.content
        logger.info(f"LLM returned plan (length={len(plan_text)}): '{plan_text[:150]}...'")

        # Parse the plan
        plan = self._parse_plan(plan_text)

        return plan

    def _parse_plan(self, plan_text: str) -> List[Dict[str, Any]]:
        """
        Parse plan text into structured subtasks

        Args:
            plan_text: Plan text from LLM

        Returns:
            List of subtask dictionaries
        """
        plan = []
        lines = plan_text.split('\n')

        for line in lines:
            line = line.strip()
            if not line or not any(char.isdigit() for char in line[:3]):
                continue

            # Try to parse format: "1. [Subtask] -> [Agent]"
            if '->' in line:
                parts = line.split('->')
                if len(parts) == 2:
                    subtask = parts[0].split('.', 1)[-1].strip()
                    agent_name = parts[1].strip()

                    # Find matching child agent
                    agent_id = None
                    for child in self.children.values():
                        if child.name.lower() in agent_name.lower():
                            agent_id = child.agent_id
                            break

                    if agent_id:
                        plan.append({
                            "subtask": subtask,
                            "agent_id": agent_id,
                            "agent_name": agent_name
                        })

        # If parsing failed, create simple plan
        if not plan:
            logger.info(f"Plan parsing did not find explicit assignments. Plan text was: '{plan_text[:200]}...'")
            logger.info("Using default distribution: assigning entire task to first child agent")
            for child in list(self.children.values())[:1]:  # Just use first child
                plan.append({
                    "subtask": plan_text,
                    "agent_id": child.agent_id,
                    "agent_name": child.name
                })
                logger.info(f"Assigned task to: {child.name}")

        return plan

    async def _execute_plan(
        self,
        plan: List[Dict[str, Any]],
        conversation_id: str
    ) -> Dict[str, str]:
        """
        Execute the plan by delegating to child agents

        Args:
            plan: List of subtasks
            conversation_id: Conversation ID

        Returns:
            Dictionary mapping agent_id to result
        """
        logger.info(f"Coordinator {self.name} executing plan with {len(plan)} subtasks")
        results = {}

        # Execute subtasks in parallel
        tasks = []
        for item in plan:
            logger.info(f"  Delegating to {item['agent_name']}: '{item['subtask'][:80]}...'")
            agent_id = item["agent_id"]
            subtask = item["subtask"]

            if agent_id in self.children:
                task = self._delegate_to_child(
                    agent_id,
                    subtask,
                    conversation_id
                )
                tasks.append((agent_id, task))

        # Wait for all tasks to complete
        for agent_id, task in tasks:
            try:
                result = await task
                results[agent_id] = result
            except Exception as e:
                logger.error(f"Error executing subtask for agent {agent_id}: {e}")
                results[agent_id] = f"Error: {str(e)}"

        return results

    async def _delegate_to_child(
        self,
        agent_id: str,
        subtask: str,
        conversation_id: str
    ) -> str:
        """
        Delegate a subtask to a child agent

        Args:
            agent_id: ID of the child agent
            subtask: Subtask description
            conversation_id: Conversation ID

        Returns:
            Result from child agent
        """
        child = self.children[agent_id]

        # Create request message
        message = AgentMessage(
            sender=self.agent_id,
            receiver=agent_id,
            conversation_id=conversation_id,
            message_type=MessageType.REQUEST,
            content=subtask
        )

        # Process message directly (synchronous delegation)
        logger.info(f"Coordinator {self.name} delegating to {child.name}")

        response = await child.process_message(message)

        if response and response.message_type == MessageType.RESULT:
            return str(response.content)
        elif response and response.message_type == MessageType.ERROR:
            return f"Error: {response.content}"
        else:
            return "No response from agent"

    async def _synthesize_results(
        self,
        original_task: str,
        plan: List[Dict[str, Any]],
        results: Dict[str, str]
    ) -> str:
        """
        Synthesize final result from subtask results

        Args:
            original_task: The original task
            plan: The execution plan
            results: Results from child agents

        Returns:
            Synthesized final result
        """
        if not self.llm_provider:
            # Simple concatenation
            return "\n\n".join(results.values())

        # Use LLM to synthesize
        synthesis_prompt = f"""Original task: {original_task}

The task was broken down and executed. Here are the results:

"""
        for item in plan:
            agent_id = item["agent_id"]
            agent_name = item.get("agent_name", agent_id)
            subtask = item["subtask"]
            result = results.get(agent_id, "No result")

            synthesis_prompt += f"\nSubtask: {subtask}\nAgent: {agent_name}\nResult: {result}\n"

        synthesis_prompt += "\n\nPlease synthesize these results into a coherent final answer to the original task."

        messages = [
            {"role": "system", "content": "You are a coordinator synthesizing results from multiple agents."},
            {"role": "user", "content": synthesis_prompt}
        ]

        response = await self.llm_provider.generate_chat(messages=messages)
        return response.content

    async def _handle_child_result(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Handle a result message from a child agent

        Args:
            message: Result message

        Returns:
            Acknowledgment or None
        """
        logger.debug(
            f"Coordinator {self.name} received result from {message.sender}"
        )

        # Post to blackboard
        await self.blackboard.post(
            author=message.sender,
            content=message.content,
            entry_type="child_result",
            tags={"result"}
        )

        return None  # No immediate reply needed

    def get_status(self) -> Dict[str, Any]:
        """Get coordinator status"""
        status = super().get_status()
        status["num_children"] = len(self.children)
        status["children"] = [child.name for child in self.children.values()]
        status["blackboard_entries"] = len(self.blackboard.entries)
        return status
