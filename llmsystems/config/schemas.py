"""
Configuration schemas for multi-agent systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    """LLM provider configuration"""
    type: str = Field(..., description="Provider type (azure_openai, openai, anthropic, local)")
    model: str = Field(..., description="Model name")
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    deployment: Optional[str] = None
    api_version: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    additional_params: Dict[str, Any] = Field(default_factory=dict)


class ToolConfig(BaseModel):
    """Tool configuration"""
    type: str = Field(..., description="Tool type (WebSearch, Calculator, PythonREPL, etc.)")
    name: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Agent configuration"""
    name: str
    type: str = Field(..., description="Agent type (worker, coordinator)")
    role: Optional[str] = None
    llm: Optional[str] = None  # Reference to LLM config
    tools: List[str] = Field(default_factory=list)  # Tool names
    system_prompt: Optional[str] = None
    children: List[str] = Field(default_factory=list)  # For coordinators


class SystemConfig(BaseModel):
    """Complete system configuration"""
    name: str
    description: Optional[str] = None
    llm_providers: Dict[str, LLMConfig] = Field(default_factory=dict)
    tools: Dict[str, ToolConfig] = Field(default_factory=dict)
    agents: List[AgentConfig]
    top_agent: str  # Name of the top-level agent
