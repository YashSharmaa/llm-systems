"""
Azure OpenAI provider implementation

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, List, Optional, Union
import os
import json

from llmsystems.providers.base_provider import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class AzureOpenAIProvider(BaseLLMProvider):
    """
    Provider for Azure OpenAI Service

    Supports:
    - Latest API versions (2024-10-21 GA, 2024-12-01-preview)
    - GPT-5 with proper parameter handling
    - Multi-modal content (text, images, audio)
    - Structured outputs with JSON Schema
    - Tool/function calling
    - Embeddings with text-embedding-3-large

    Requires:
    - Azure OpenAI endpoint
    - API key
    - Deployment name
    - API version
    """

    def __init__(
        self,
        model: str,
        deployment: str,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        embedding_deployment: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Azure OpenAI provider

        Args:
            model: Model name (e.g., 'gpt-5', 'gpt-4', 'gpt-4o', 'gpt-35-turbo')
            deployment: Azure deployment name
            endpoint: Azure OpenAI endpoint URL
            api_key: Azure OpenAI API key
            api_version: API version (defaults to env or 2024-10-21)
            embedding_deployment: Deployment name for embeddings (default: text-embedding-3-large)
            **kwargs: Additional configuration
        """
        super().__init__(model, api_key, **kwargs)

        self.deployment = deployment
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_key = api_key or os.getenv("AZURE_OPENAI_KEY")
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self.embedding_deployment = embedding_deployment or os.getenv(
            "AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large"
        )

        if not self.endpoint or not self.api_key:
            raise ValueError(
                "Azure OpenAI endpoint and API key are required. "
                "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY environment variables "
                "or pass them as arguments."
            )

        # Initialize OpenAI client
        try:
            from openai import AsyncAzureOpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install openai>=1.50.0"
            )

        self.client = AsyncAzureOpenAI(
            azure_endpoint=self.endpoint,
            api_key=self.api_key,
            api_version=self.api_version,
        )

        # Detect model capabilities
        self.is_gpt5 = "gpt-5" in self.model.lower()
        self.is_gpt4o = "gpt-4o" in self.model.lower()
        self.supports_vision = self.is_gpt4o or "vision" in self.model.lower()

        logger.info(
            f"Initialized AzureOpenAIProvider: model={model}, deployment={deployment}, "
            f"api_version={self.api_version}, gpt5={self.is_gpt5}"
        )

    async def generate_chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate chat completion using Azure OpenAI

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            functions: Legacy function definitions (deprecated, use tools)
            tools: Tool definitions for function calling
            response_format: Response format for structured outputs (e.g., {"type": "json_object"})
            **kwargs: Additional parameters

        Returns:
            LLMResponse with the completion
        """
        try:
            # Prepare parameters
            params = {
                "model": self.deployment,  # Azure uses deployment name
                "messages": messages,
            }

            # Temperature: GPT-5 only supports default value of 1
            # For other models, allow 0-2 range
            if self.is_gpt5:
                # GPT-5: Only set temperature if explicitly 1.0, otherwise omit
                if temperature == 1.0:
                    params["temperature"] = temperature
            else:
                params["temperature"] = temperature

            # Max tokens parameter differs between models
            if max_tokens:
                if self.is_gpt5:
                    # GPT-5 uses max_completion_tokens
                    params["max_completion_tokens"] = max_tokens
                else:
                    params["max_tokens"] = max_tokens

            # Tool/function calling
            if tools:
                params["tools"] = tools
                params["tool_choice"] = kwargs.get("tool_choice", "auto")
            elif functions:
                # Legacy functions support
                params["functions"] = functions
                params["function_call"] = kwargs.get("function_call", "auto")

            # Structured output via response_format
            if response_format:
                params["response_format"] = response_format

            # Other optional parameters
            if "top_p" in kwargs:
                params["top_p"] = kwargs["top_p"]
            if "frequency_penalty" in kwargs:
                params["frequency_penalty"] = kwargs["frequency_penalty"]
            if "presence_penalty" in kwargs:
                params["presence_penalty"] = kwargs["presence_penalty"]
            if "seed" in kwargs:
                params["seed"] = kwargs["seed"]

            # Make API call
            response = await self.client.chat.completions.create(**params)

            # Extract response
            choice = response.choices[0]
            message = choice.message

            # Handle tool calls (modern API)
            tool_calls = None
            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in message.tool_calls
                ]

            # Handle legacy function calls
            function_call = None
            if hasattr(message, "function_call") and message.function_call:
                function_call = {
                    "name": message.function_call.name,
                    "arguments": message.function_call.arguments,
                }

            return LLMResponse(
                content=message.content or "",
                tokens_used=response.usage.total_tokens,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                model=self.deployment,
                function_call=function_call,
                finish_reason=choice.finish_reason,
                metadata={
                    "response_id": response.id,
                    "model": response.model,
                    "tool_calls": tool_calls,
                    "system_fingerprint": getattr(response, "system_fingerprint", None),
                }
            )

        except Exception as e:
            logger.error(f"Error in Azure OpenAI chat completion: {e}")
            raise

    async def generate_response(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response (alias for generate_chat to match expected interface)

        This method is called by WorkerAgent and other components.
        It delegates to generate_chat with proper parameter mapping.
        """
        return await self.generate_chat(
            messages=messages,
            tools=tools,
            **kwargs
        )

    async def generate_text(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """Generate text from a prompt"""
        messages = [{"role": "user", "content": prompt}]
        response = await self.generate_chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return response.content

    async def embed(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using Azure OpenAI"""
        if not self.embedding_deployment:
            raise ValueError(
                "Embedding deployment not configured. "
                "Set embedding_deployment parameter."
            )

        try:
            response = await self.client.embeddings.create(
                model=self.embedding_deployment,
                input=texts,
            )

            embeddings = [item.embedding for item in response.data]
            return embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken"""
        try:
            import tiktoken

            # Get encoding for the model
            encoding_name = "cl100k_base"  # Default for GPT-4
            if "gpt-35" in self.model.lower() or "gpt-3.5" in self.model.lower():
                encoding_name = "cl100k_base"

            encoding = tiktoken.get_encoding(encoding_name)
            return len(encoding.encode(text))

        except ImportError:
            # Fall back to approximation if tiktoken not available
            logger.warning("tiktoken not installed, using approximation")
            return super().count_tokens(text)
        except Exception as e:
            logger.warning(f"Error counting tokens: {e}, using approximation")
            return super().count_tokens(text)
