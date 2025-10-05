"""
Anthropic Claude provider implementation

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
import os

from llmsystems.providers.base_provider import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseLLMProvider):
    """
    Provider for Anthropic Claude API

    Requires:
    - Anthropic API key
    """

    def __init__(
        self,
        model: str = "claude-3-opus-20240229",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Anthropic provider

        Args:
            model: Model name (e.g., 'claude-3-opus-20240229', 'claude-3-sonnet-20240229')
            api_key: Anthropic API key
            **kwargs: Additional configuration
        """
        super().__init__(model, api_key, **kwargs)

        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Anthropic API key is required. "
                "Set ANTHROPIC_API_KEY environment variable or pass as argument."
            )

        # Initialize Anthropic client
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "Anthropic package not installed. Install with: pip install anthropic"
            )

        self.client = AsyncAnthropic(api_key=self.api_key)

        logger.info(f"Initialized AnthropicProvider with model '{model}'")

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1024,
        functions: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate chat completion using Anthropic Claude"""
        try:
            # Anthropic has a different message format
            # Extract system message if present
            system_message = None
            formatted_messages = []

            for msg in messages:
                if msg["role"] == "system":
                    system_message = msg["content"]
                else:
                    formatted_messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })

            # Prepare parameters
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_tokens": max_tokens or 1024,
                "temperature": temperature,
            }

            if system_message:
                params["system"] = system_message

            # Anthropic uses tools instead of functions
            if functions:
                params["tools"] = [
                    {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {}),
                    }
                    for func in functions
                ]

            # Make API call
            response = await self.client.messages.create(**params)

            # Extract content
            content = ""
            function_call = None

            for block in response.content:
                if block.type == "text":
                    content += block.text
                elif block.type == "tool_use":
                    # Handle tool use
                    function_call = {
                        "name": block.name,
                        "arguments": str(block.input),
                    }

            # Anthropic doesn't provide token counts in the same way
            # Estimate based on content
            prompt_tokens = self.count_tokens("".join([m["content"] for m in messages]))
            completion_tokens = self.count_tokens(content)

            return LLMResponse(
                content=content,
                tokens_used=prompt_tokens + completion_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=self.model,
                function_call=function_call,
                finish_reason=response.stop_reason,
                metadata={
                    "response_id": response.id,
                    "model": response.model,
                }
            )

        except Exception as e:
            logger.error(f"Error in Anthropic chat completion: {e}")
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
            functions=tools,
            **kwargs
        )

    async def generate_text(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1024,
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
        """
        Generate embeddings using fallback provider (Azure OpenAI by default).

        Note: Anthropic doesn't provide an embedding API yet.
        This uses Azure OpenAI as fallback. Set AZURE_OPENAI_KEY environment variable.
        """
        # Fallback to Azure OpenAI for embeddings
        try:
            from llmsystems.providers.azure_openai import AzureOpenAIProvider

            # Create Azure provider for embeddings
            azure_provider = AzureOpenAIProvider(
                model="text-embedding-3-large",
                deployment=os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large"),
                endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                api_key=os.getenv("AZURE_OPENAI_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
            )

            logger.info(
                "Using Azure OpenAI fallback for embeddings "
                "(Anthropic does not provide embedding API)"
            )

            return await azure_provider.embed(texts, **kwargs)

        except Exception as e:
            logger.error(f"Failed to use Azure OpenAI fallback for embeddings: {e}")
            raise NotImplementedError(
                "Anthropic does not provide embeddings API. "
                "Azure OpenAI fallback failed. "
                "Set AZURE_OPENAI_KEY and AZURE_OPENAI_ENDPOINT environment variables, "
                "or use a different provider for embeddings."
            )

    def count_tokens(self, text: str) -> int:
        """
        Count tokens.

        Anthropic uses their own tokenizer, but we'll use approximation
        since the tokenizer isn't publicly available.
        """
        # Claude uses roughly similar tokenization to GPT
        # Use approximation: ~4 characters per token
        return len(text) // 4
