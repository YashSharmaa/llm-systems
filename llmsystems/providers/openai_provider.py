"""
OpenAI provider implementation (direct API)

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


class OpenAIProvider(BaseLLMProvider):
    """
    Provider for OpenAI API

    Requires:
    - OpenAI API key
    """

    def __init__(
        self,
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize OpenAI provider

        Args:
            model: Model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
            api_key: OpenAI API key
            organization: Optional organization ID
            **kwargs: Additional configuration
        """
        super().__init__(model, api_key, **kwargs)

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.organization = organization or os.getenv("OPENAI_ORG_ID")

        if not self.api_key:
            raise ValueError(
                "OpenAI API key is required. "
                "Set OPENAI_API_KEY environment variable or pass as argument."
            )

        # Initialize OpenAI client
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install openai>=1.0.0"
            )

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            organization=self.organization,
        )

        logger.info(f"Initialized OpenAIProvider with model '{model}'")

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate chat completion using OpenAI"""
        try:
            # Prepare parameters
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            }

            if max_tokens:
                params["max_tokens"] = max_tokens

            if functions:
                params["tools"] = [
                    {"type": "function", "function": func}
                    for func in functions
                ]
                params["tool_choice"] = kwargs.get("tool_choice", "auto")

            # Make API call
            response = await self.client.chat.completions.create(**params)

            # Extract response
            choice = response.choices[0]
            message = choice.message

            # Handle tool calls (new format)
            function_call = None
            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_call = message.tool_calls[0]
                function_call = {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }

            return LLMResponse(
                content=message.content or "",
                tokens_used=response.usage.total_tokens,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                model=self.model,
                function_call=function_call,
                finish_reason=choice.finish_reason,
                metadata={
                    "response_id": response.id,
                    "system_fingerprint": getattr(response, "system_fingerprint", None),
                }
            )

        except Exception as e:
            logger.error(f"Error in OpenAI chat completion: {e}")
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
        model: str = "text-embedding-3-small",
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using OpenAI"""
        try:
            response = await self.client.embeddings.create(
                model=model,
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
            try:
                encoding = tiktoken.encoding_for_model(self.model)
            except KeyError:
                # Default to cl100k_base for unknown models
                encoding = tiktoken.get_encoding("cl100k_base")

            return len(encoding.encode(text))

        except ImportError:
            logger.warning("tiktoken not installed, using approximation")
            return super().count_tokens(text)
        except Exception as e:
            logger.warning(f"Error counting tokens: {e}, using approximation")
            return super().count_tokens(text)
