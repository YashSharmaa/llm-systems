"""
LLM provider adapters for multi-model support

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from llmsystems.providers.base_provider import BaseLLMProvider, LLMResponse
from llmsystems.providers.azure_openai import AzureOpenAIProvider
from llmsystems.providers.openai_provider import OpenAIProvider
from llmsystems.providers.anthropic_provider import AnthropicProvider
from llmsystems.providers.gemini_provider import GeminiProvider
from llmsystems.providers.cohere_provider import CohereProvider

__all__ = [
    "BaseLLMProvider",
    "LLMResponse",
    "AzureOpenAIProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "CohereProvider",
]
