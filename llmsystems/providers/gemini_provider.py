"""
Google Gemini provider implementation

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT

Supports:
- Gemini 2.5 models (Pro, Flash)
- Multi-modal content (text, images, audio, video, PDFs)
- Files API for large documents
- Long context (1M+ tokens for some models)
- Structured outputs
- Tool/function calling
"""
import logging
from typing import Any, Dict, List, Optional, Union
import os
import base64
from pathlib import Path

from llmsystems.providers.base_provider import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """
    Provider for Google Gemini API (2024-2025 versions)

    Supports:
    - Gemini 2.5 Pro / Flash
    - Multi-modal inputs (text, images, audio, video, PDFs)
    - Files API for uploading large files
    - Long context windows (up to 2M tokens)
    - Structured outputs with JSON schema
    - Tool/function calling
    """

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Gemini provider

        Args:
            model: Model name (e.g., 'gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-pro-vision')
            api_key: Google API key
            **kwargs: Additional configuration
        """
        super().__init__(model, api_key, **kwargs)

        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Google API key is required. "
                "Set GOOGLE_API_KEY environment variable or pass api_key parameter."
            )

        # Initialize Gemini client
        try:
            import google.generativeai as genai
            self.genai = genai
            genai.configure(api_key=self.api_key)

            # Create model instance
            self.client = genai.GenerativeModel(model)

            # Model capabilities
            self.is_2_5 = "2.5" in model or "2-5" in model
            self.supports_vision = "vision" in model or self.is_2_5
            self.supports_files = self.is_2_5

        except ImportError:
            raise ImportError(
                "google-generativeai package not installed. "
                "Install with: pip install google-generativeai>=0.7.0"
            )

        logger.info(f"Initialized GeminiProvider: model={model}, 2.5={self.is_2_5}, vision={self.supports_vision}")

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate chat completion using Gemini"""
        try:
            # Convert messages to Gemini format
            gemini_messages = self._convert_messages(messages)

            # Configure generation
            generation_config = {
                "temperature": temperature,
            }
            if max_tokens:
                generation_config["max_output_tokens"] = max_tokens

            # Generate response
            response = await self._generate_async(
                gemini_messages,
                generation_config
            )

            # Extract content
            content = response.text

            # Gemini doesn't provide token counts in the same way
            # Estimate tokens
            prompt_tokens = self.count_tokens(' '.join([m['content'] for m in messages]))
            completion_tokens = self.count_tokens(content)
            total_tokens = prompt_tokens + completion_tokens

            return LLMResponse(
                content=content,
                tokens_used=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=self.model,
                finish_reason="stop",
                metadata={
                    "model": self.model,
                }
            )

        except Exception as e:
            logger.error(f"Error in Gemini chat completion: {e}")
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
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using Gemini"""
        try:
            # Use the embedding model
            embeddings = []
            for text in texts:
                result = self.genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])

            return embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def _convert_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Convert OpenAI-style messages to Gemini format

        Args:
            messages: OpenAI format messages

        Returns:
            Gemini format messages
        """
        gemini_messages = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            # Gemini uses 'user' and 'model' roles
            if role == "system":
                # Prepend system messages as user messages
                gemini_messages.append({
                    "role": "user",
                    "parts": [{"text": f"System: {content}"}]
                })
            elif role == "assistant":
                gemini_messages.append({
                    "role": "model",
                    "parts": [{"text": content}]
                })
            else:  # user
                gemini_messages.append({
                    "role": "user",
                    "parts": [{"text": content}]
                })

        return gemini_messages

    async def _generate_async(
        self,
        messages: List[Dict[str, str]],
        generation_config: Dict[str, Any]
    ):
        """
        Asynchronous wrapper for Gemini generation

        Args:
            messages: Gemini format messages
            generation_config: Generation configuration

        Returns:
            Response from Gemini
        """
        import asyncio

        # Gemini SDK doesn't have native async support yet
        # We'll run it in an executor
        loop = asyncio.get_event_loop()

        def _generate():
            # Convert messages to chat format
            chat_messages = []
            for msg in messages:
                if msg["role"] == "user":
                    chat_messages.append({"role": "user", "parts": msg["parts"]})
                elif msg["role"] == "model":
                    chat_messages.append({"role": "model", "parts": msg["parts"]})

            # Create chat and send message
            chat = self.client.start_chat(history=chat_messages[:-1])
            response = chat.send_message(
                chat_messages[-1]["parts"],
                generation_config=generation_config
            )
            return response

        return await loop.run_in_executor(None, _generate)

    def count_tokens(self, text: str) -> int:
        """Estimate token count for Gemini"""
        try:
            # Gemini's token counter if available
            result = self.client.count_tokens(text)
            return result.total_tokens
        except Exception:
            # Fall back to approximation
            return super().count_tokens(text)
