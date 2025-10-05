"""
MCP (Model Context Protocol) Client Implementation

Anthropic's Model Context Protocol for standardized tool/data access
https://modelcontextprotocol.io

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
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import json

logger = logging.getLogger(__name__)


class MCPResourceType(str, Enum):
    """MCP resource types"""
    TEXT = "text"
    BLOB = "blob"
    IMAGE = "image"
    FILE = "file"


@dataclass
class MCPResource:
    """MCP Resource"""
    uri: str
    name: str
    description: Optional[str] = None
    mime_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPTool:
    """MCP Tool definition"""
    name: str
    description: str
    input_schema: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPPrompt:
    """MCP Prompt template"""
    name: str
    description: str
    arguments: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class MCPClient:
    """
    Client for connecting to MCP servers

    MCP enables standardized access to:
    - Resources (files, databases, APIs)
    - Tools (functions agents can call)
    - Prompts (reusable prompt templates)
    """

    def __init__(
        self,
        server_url: str,
        server_name: str = "mcp-server",
        timeout: float = 30.0,
        **kwargs
    ):
        """
        Initialize MCP client

        Args:
            server_url: URL of MCP server
            server_name: Name of the server
            timeout: Request timeout in seconds
            **kwargs: Additional configuration
        """
        self.server_url = server_url
        self.server_name = server_name
        self.timeout = timeout
        self.session_id: Optional[str] = None
        self.capabilities: Dict[str, Any] = {}

        # Cached resources, tools, prompts
        self._resources: Dict[str, MCPResource] = {}
        self._tools: Dict[str, MCPTool] = {}
        self._prompts: Dict[str, MCPPrompt] = {}

        logger.info(f"Initialized MCP client for server: {server_name} at {server_url}")

    async def connect(self) -> None:
        """Initialize connection to MCP server"""
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                # Send initialize request
                async with session.post(
                    f"{self.server_url}/initialize",
                    json={
                        "protocolVersion": "1.0",
                        "capabilities": {
                            "resources": {},
                            "tools": {},
                            "prompts": {}
                        },
                        "clientInfo": {
                            "name": "llm-systems",
                            "version": "0.3.0"
                        }
                    },
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        self.capabilities = data.get("capabilities", {})
                        self.session_id = data.get("sessionId")
                        logger.info(f"Connected to MCP server: {self.server_name}")
                        logger.info(f"Server capabilities: {list(self.capabilities.keys())}")
                    else:
                        raise Exception(f"Failed to initialize: {response.status}")

                # Discover resources, tools, prompts
                await self._discover_resources(session)
                await self._discover_tools(session)
                await self._discover_prompts(session)

        except ImportError:
            raise ImportError("aiohttp required for MCP client. Install with: pip install aiohttp")
        except Exception as e:
            logger.error(f"Error connecting to MCP server: {e}")
            raise

    async def _discover_resources(self, session) -> None:
        """Discover available resources from server"""
        try:
            async with session.post(
                f"{self.server_url}/resources/list",
                json={"sessionId": self.session_id},
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    resources = data.get("resources", [])

                    for res in resources:
                        resource = MCPResource(
                            uri=res["uri"],
                            name=res["name"],
                            description=res.get("description"),
                            mime_type=res.get("mimeType"),
                            metadata=res.get("metadata", {})
                        )
                        self._resources[res["uri"]] = resource

                    logger.info(f"Discovered {len(self._resources)} resources")

        except Exception as e:
            logger.warning(f"Failed to discover resources: {e}")

    async def _discover_tools(self, session) -> None:
        """Discover available tools from server"""
        try:
            async with session.post(
                f"{self.server_url}/tools/list",
                json={"sessionId": self.session_id},
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    tools = data.get("tools", [])

                    for tool in tools:
                        mcp_tool = MCPTool(
                            name=tool["name"],
                            description=tool["description"],
                            input_schema=tool["inputSchema"],
                            metadata=tool.get("metadata", {})
                        )
                        self._tools[tool["name"]] = mcp_tool

                    logger.info(f"Discovered {len(self._tools)} tools")

        except Exception as e:
            logger.warning(f"Failed to discover tools: {e}")

    async def _discover_prompts(self, session) -> None:
        """Discover available prompts from server"""
        try:
            async with session.post(
                f"{self.server_url}/prompts/list",
                json={"sessionId": self.session_id},
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    prompts = data.get("prompts", [])

                    for prompt in prompts:
                        mcp_prompt = MCPPrompt(
                            name=prompt["name"],
                            description=prompt["description"],
                            arguments=prompt.get("arguments", []),
                            metadata=prompt.get("metadata", {})
                        )
                        self._prompts[prompt["name"]] = mcp_prompt

                    logger.info(f"Discovered {len(self._prompts)} prompts")

        except Exception as e:
            logger.warning(f"Failed to discover prompts: {e}")

    async def read_resource(self, uri: str) -> str:
        """
        Read a resource from the MCP server

        Args:
            uri: Resource URI

        Returns:
            Resource content
        """
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.server_url}/resources/read",
                    json={
                        "sessionId": self.session_id,
                        "uri": uri
                    },
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        contents = data.get("contents", [])

                        if contents:
                            # Return first content item (text or base64)
                            content = contents[0]
                            if content.get("text"):
                                return content["text"]
                            elif content.get("blob"):
                                # Base64 blob
                                return content["blob"]

                        return ""
                    else:
                        raise Exception(f"Failed to read resource: {response.status}")

        except Exception as e:
            logger.error(f"Error reading resource {uri}: {e}")
            raise

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Call a tool on the MCP server

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments

        Returns:
            Tool result
        """
        if tool_name not in self._tools:
            raise ValueError(f"Tool '{tool_name}' not found on server")

        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.server_url}/tools/call",
                    json={
                        "sessionId": self.session_id,
                        "name": tool_name,
                        "arguments": arguments
                    },
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data.get("content", [])
                    else:
                        error_data = await response.json()
                        raise Exception(f"Tool call failed: {error_data.get('error', response.status)}")

        except Exception as e:
            logger.error(f"Error calling tool {tool_name}: {e}")
            raise

    async def get_prompt(self, prompt_name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        """
        Get a filled prompt template from the server

        Args:
            prompt_name: Name of the prompt
            arguments: Arguments to fill into the prompt

        Returns:
            Filled prompt text
        """
        if prompt_name not in self._prompts:
            raise ValueError(f"Prompt '{prompt_name}' not found on server")

        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.server_url}/prompts/get",
                    json={
                        "sessionId": self.session_id,
                        "name": prompt_name,
                        "arguments": arguments or {}
                    },
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        messages = data.get("messages", [])

                        # Combine messages into a single prompt
                        prompt_parts = []
                        for msg in messages:
                            role = msg.get("role", "user")
                            content = msg.get("content", {}).get("text", "")
                            prompt_parts.append(f"{role}: {content}")

                        return "\n\n".join(prompt_parts)
                    else:
                        raise Exception(f"Failed to get prompt: {response.status}")

        except Exception as e:
            logger.error(f"Error getting prompt {prompt_name}: {e}")
            raise

    def list_resources(self) -> List[MCPResource]:
        """List all available resources"""
        return list(self._resources.values())

    def list_tools(self) -> List[MCPTool]:
        """List all available tools"""
        return list(self._tools.values())

    def list_prompts(self) -> List[MCPPrompt]:
        """List all available prompts"""
        return list(self._prompts.values())

    async def disconnect(self) -> None:
        """Close connection to MCP server"""
        logger.info(f"Disconnected from MCP server: {self.server_name}")
        self.session_id = None


class MCPToolAdapter:
    """
    Adapter to use MCP tools as LLM-Systems tools
    """

    def __init__(self, mcp_client: MCPClient, tool_name: str):
        """
        Initialize MCP tool adapter

        Args:
            mcp_client: Connected MCP client
            tool_name: Name of the MCP tool to wrap
        """
        self.mcp_client = mcp_client
        self.tool_name = tool_name

        if tool_name not in mcp_client._tools:
            raise ValueError(f"Tool '{tool_name}' not found in MCP server")

        self.mcp_tool = mcp_client._tools[tool_name]
        self.name = tool_name
        self.description = self.mcp_tool.description

    async def run(self, input_data: Any, **kwargs) -> str:
        """
        Execute the MCP tool

        Args:
            input_data: Tool input (will be converted to arguments)
            **kwargs: Additional arguments

        Returns:
            Tool result as string
        """
        # Convert input to arguments dict
        if isinstance(input_data, dict):
            arguments = input_data
        else:
            arguments = {"input": str(input_data)}

        # Merge kwargs
        arguments.update(kwargs)

        # Call MCP tool
        result = await self.mcp_client.call_tool(self.tool_name, arguments)

        # Format result
        if isinstance(result, list):
            parts = []
            for item in result:
                if isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                else:
                    parts.append(str(item))
            return "\n".join(parts)

        return str(result)

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get tool parameters schema"""
        return self.mcp_tool.input_schema
