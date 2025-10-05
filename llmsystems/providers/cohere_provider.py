"""
Cohere API provider implementation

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


class CohereProvider(BaseLLMProvider):
    """
    Provider for Cohere API

    Supports:
    - Command models (command, command-light, command-nightly)
    - Chat and text generation
    - Embeddings
    - RAG capabilities
    """

    def __init__(
        self,
        model: str = "command",
        api_key: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Cohere provider

        Args:
            model: Model name (e.g., 'command', 'command-light', 'command-nightly')
            api_key: Cohere API key
            **kwargs: Additional configuration
        """
        super().__init__(model, api_key, **kwargs)

        self.api_key = api_key or os.getenv("COHERE_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Cohere API key is required. "
                "Set COHERE_API_KEY environment variable or pass api_key parameter."
            )

        # Initialize Cohere client
        try:
            import cohere
            self.cohere = cohere
            self.client = cohere.AsyncClient(api_key=self.api_key)

        except ImportError:
            raise ImportError(
                "cohere package not installed. "
                "Install with: pip install cohere"
            )

        logger.info(f"Initialized CohereProvider with model '{model}'")

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate chat completion using Cohere"""
        try:
            # Convert messages to Cohere chat format
            chat_history, message = self._convert_messages(messages)

            # Prepare parameters
            params = {
                "model": self.model,
                "message": message,
                "temperature": temperature,
            }

            if chat_history:
                params["chat_history"] = chat_history

            if max_tokens:
                params["max_tokens"] = max_tokens

            # If preamble (system message) is needed
            preamble = self._extract_preamble(messages)
            if preamble:
                params["preamble"] = preamble

            # Generate response
            response = await self.client.chat(**params)

            # Extract content
            content = response.text

            # Get token usage
            # Cohere provides token counts in meta if available
            prompt_tokens = getattr(response.meta, 'tokens', {}).get('input_tokens', 0)
            completion_tokens = getattr(response.meta, 'tokens', {}).get('output_tokens', 0)

            if prompt_tokens == 0:
                # Estimate if not provided
                prompt_tokens = self.count_tokens(' '.join([m['content'] for m in messages]))
            if completion_tokens == 0:
                completion_tokens = self.count_tokens(content)

            total_tokens = prompt_tokens + completion_tokens

            return LLMResponse(
                content=content,
                tokens_used=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=self.model,
                finish_reason=getattr(response, 'finish_reason', 'COMPLETE'),
                metadata={
                    "response_id": getattr(response, 'response_id', None),
                    "generation_id": getattr(response, 'generation_id', None),
                }
            )

        except Exception as e:
            logger.error(f"Error in Cohere chat completion: {e}")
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
        try:
            params = {
                "model": self.model,
                "prompt": prompt,
                "temperature": temperature,
            }

            if max_tokens:
                params["max_tokens"] = max_tokens

            response = await self.client.generate(**params)

            return response.generations[0].text

        except Exception as e:
            logger.error(f"Error in Cohere text generation: {e}")
            raise

    async def embed(
        self,
        texts: List[str],
        input_type: str = "search_document",
        **kwargs
    ) -> List[List[float]]:
        """
        Generate embeddings using Cohere

        Args:
            texts: List of texts to embed
            input_type: Type of input ('search_document', 'search_query', 'classification', 'clustering')
            **kwargs: Additional parameters

        Returns:
            List of embedding vectors
        """
        try:
            response = await self.client.embed(
                texts=texts,
                model="embed-english-v3.0",
                input_type=input_type
            )

            return response.embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def _convert_messages(self, messages: List[Dict[str, str]]) -> tuple:
        """
        Convert OpenAI-style messages to Cohere format

        Args:
            messages: OpenAI format messages

        Returns:
            Tuple of (chat_history, last_message)
        """
        chat_history = []
        last_message = ""

        for i, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"]

            # Skip system messages (they go in preamble)
            if role == "system":
                continue

            # Last user message becomes the message parameter
            if i == len(messages) - 1 and role == "user":
                last_message = content
            else:
                # Add to chat history
                if role == "user":
                    chat_history.append({
                        "role": "USER",
                        "message": content
                    })
                elif role == "assistant":
                    chat_history.append({
                        "role": "CHATBOT",
                        "message": content
                    })

        return chat_history, last_message

    def _extract_preamble(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """
        Extract system message as preamble

        Args:
            messages: OpenAI format messages

        Returns:
            System message content or None
        """
        for msg in messages:
            if msg["role"] == "system":
                return msg["content"]
        return None

    def count_tokens(self, text: str) -> int:
        """Estimate token count for Cohere"""
        # Cohere uses similar tokenization to GPT
        # Approximate: 1 token ~= 4 characters
        return len(text) // 4
