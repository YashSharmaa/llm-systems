"""
WorkerAgent - an agent that performs tasks using LLM and tools

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
import json
from typing import Any, Dict, List, Optional
import re

from llmsystems.core.base_agent import BaseAgent
from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.providers.base_provider import BaseLLMProvider

logger = logging.getLogger(__name__)


class WorkerAgent(BaseAgent):
    """
    A worker agent that performs specific tasks using an LLM and tools.

    Worker agents are typically leaf nodes in the hierarchy that:
    - Execute atomic tasks
    - Use tools to gather information or take actions
    - Generate outputs based on their specialized role
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        role: str = "worker",
        llm_provider: Optional[BaseLLMProvider] = None,
        tools: Optional[List[Any]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize worker agent

        Args:
            agent_id: Unique identifier
            name: Human-readable name
            role: Role description for the agent
            llm_provider: LLM provider instance
            tools: List of tools available to the agent
            system_prompt: System prompt defining agent behavior
            **kwargs: Additional configuration
        """
        super().__init__(
            agent_id=agent_id,
            name=name,
            llm_provider=llm_provider,
            tools=tools,
            **kwargs
        )

        self.role = role
        self.system_prompt = system_prompt or self._default_system_prompt()

        logger.info(f"Initialized WorkerAgent '{self.name}' with role '{self.role}'")

    def _default_system_prompt(self) -> str:
        """Generate default system prompt"""
        tool_descriptions = ""
        if self.tools:
            tool_descriptions = "\n\nAvailable tools:\n"
            for tool in self.tools:
                tool_descriptions += f"- {tool.name}: {tool.description}\n"

        return f"""You are a specialized AI agent with the role: {self.role}

Your responsibilities:
- Complete tasks assigned to you efficiently and accurately
- Use available tools when needed to gather information or take actions
- Provide clear, concise responses
- Ask for clarification if a task is unclear
{tool_descriptions}

When you need to use a tool, respond with:
Action: [tool_name]
Input: [tool_input]

When you have a final answer, respond with:
Final Answer: [your answer]
"""

    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Process an incoming message

        Args:
            message: The message to process

        Returns:
            Response message if applicable
        """
        logger.debug(f"WorkerAgent {self.name} processing message type {message.message_type}")

        try:
            # Handle different message types
            if message.message_type == MessageType.REQUEST:
                # This is a task to perform
                result = await self._execute_task(message.content)

                return message.reply(
                    content=result,
                    message_type=MessageType.RESULT
                )

            elif message.message_type == MessageType.TOOL_RESULT:
                # Result from a tool call - continue processing
                return await self._handle_tool_result(message)

            else:
                logger.warning(
                    f"WorkerAgent {self.name} received unexpected message type: "
                    f"{message.message_type}"
                )
                return None

        except Exception as e:
            logger.error(f"Error processing message in {self.name}: {e}", exc_info=True)
            return message.reply(
                content={"error": str(e)},
                message_type=MessageType.ERROR
            )

    async def _execute_task(self, task: str, max_iterations: int = 5) -> str:
        """
        Execute a task using ReAct-style reasoning loop

        Args:
            task: The task description
            max_iterations: Maximum number of reasoning iterations

        Returns:
            Final result
        """
        if not self.llm_provider:
            raise ValueError(f"No LLM provider configured for agent {self.name}")

        # Initialize conversation with system prompt and task
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task}
        ]

        for iteration in range(max_iterations):
            logger.debug(f"WorkerAgent {self.name} iteration {iteration + 1}")

            # Get LLM response
            response = await self.llm_provider.generate_chat(
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )

            agent_response = response.content
            messages.append({"role": "assistant", "content": agent_response})

            # Check if we have a final answer
            if "Final Answer:" in agent_response:
                final_answer = agent_response.split("Final Answer:")[-1].strip()
                logger.info(f"WorkerAgent {self.name} completed task")
                return final_answer

            # Check if agent wants to use a tool
            if "Action:" in agent_response:
                tool_result = await self._handle_tool_use(agent_response)
                messages.append({
                    "role": "user",
                    "content": f"Observation: {tool_result}"
                })
                continue

            # If no clear action or answer, this might be the final response
            logger.info(f"WorkerAgent {self.name} completed task (implicit)")
            return agent_response

        # Max iterations reached
        logger.warning(f"WorkerAgent {self.name} reached max iterations")
        return "I apologize, but I couldn't complete the task within the allowed iterations."

    async def _handle_tool_use(self, response: str) -> str:
        """
        Parse and execute a tool use from the agent's response

        Args:
            response: The agent's response containing Action and Input

        Returns:
            Tool execution result
        """
        try:
            # Parse action and input
            action_match = re.search(r"Action:\s*(.+?)(?:\n|$)", response)
            input_match = re.search(r"Input:\s*(.+?)(?:\n|$)", response, re.DOTALL)

            if not action_match:
                return "Error: No action specified"

            tool_name = action_match.group(1).strip()
            tool_input = input_match.group(1).strip() if input_match else ""

            # Find the tool
            tool = None
            for t in self.tools:
                if t.name.lower() == tool_name.lower():
                    tool = t
                    break

            if not tool:
                return f"Error: Tool '{tool_name}' not found"

            # Execute tool
            logger.debug(f"WorkerAgent {self.name} executing tool {tool_name}")
            result = await tool.run(tool_input)

            return str(result)

        except Exception as e:
            logger.error(f"Error executing tool: {e}")
            return f"Error executing tool: {str(e)}"

    async def _handle_tool_result(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Handle a tool result message

        Args:
            message: Tool result message

        Returns:
            Next action or None
        """
        # This is a placeholder for handling tool results in async workflows
        # In the main execute_task loop, tool results are handled synchronously
        return None

    def set_role(self, role: str, system_prompt: Optional[str] = None) -> None:
        """
        Update the agent's role and optionally its system prompt

        Args:
            role: New role description
            system_prompt: Optional new system prompt
        """
        self.role = role
        if system_prompt:
            self.system_prompt = system_prompt
        else:
            self.system_prompt = self._default_system_prompt()

        logger.info(f"Updated agent {self.name} role to '{role}'")
