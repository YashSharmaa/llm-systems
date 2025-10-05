"""
Local LLM provider for running models locally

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
import asyncio
import os
import json

from llmsystems.providers.base_provider import BaseLLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class LocalLLMProvider(BaseLLMProvider):
    """
    Provider for local LLMs supporting multiple backends:

    Supported Backends:
    - Ollama: Easy-to-use local LLM runtime (recommended)
    - HuggingFace Transformers: Full control over model loading
    - llama.cpp: Efficient C++ inference for Llama models

    Configuration:
    - backend: "ollama", "huggingface", or "llama.cpp"
    - model: Model name/identifier
    - For HuggingFace: model_path to local files or HF hub identifier
    - For llama.cpp: model_path to .gguf file
    - For Ollama: model name from Ollama model library
    """

    def __init__(
        self,
        model: str,
        backend: str = "ollama",
        model_path: Optional[str] = None,
        device: str = "cpu",
        base_url: Optional[str] = None,
        embedding_model: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize local LLM provider

        Args:
            model: Model identifier
            backend: Backend to use ("ollama", "huggingface", "llama.cpp")
            model_path: Path to model files (for HF/llama.cpp)
            device: Device to run on ('cpu', 'cuda', 'mps')
            base_url: Base URL for Ollama API (default: http://localhost:11434)
            embedding_model: Separate embedding model name
            **kwargs: Additional configuration (temperature, top_p, etc.)
        """
        super().__init__(model, **kwargs)

        self.backend = backend.lower()
        self.model_path = model_path
        self.device = device
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.embedding_model = embedding_model or model

        # Initialize backend
        self._initialize_backend()

        logger.info(
            f"Initialized LocalLLMProvider: backend={self.backend}, model={model}, "
            f"device={device}"
        )

    def _initialize_backend(self):
        """Initialize the selected backend"""
        if self.backend == "ollama":
            self._init_ollama()
        elif self.backend == "huggingface":
            self._init_huggingface()
        elif self.backend == "llama.cpp" or self.backend == "llamacpp":
            self._init_llamacpp()
        else:
            raise ValueError(
                f"Unsupported backend: {self.backend}. "
                "Choose from: 'ollama', 'huggingface', 'llama.cpp'"
            )

    def _init_ollama(self):
        """Initialize Ollama backend"""
        try:
            # Try importing ollama package (optional dependency)
            try:
                import ollama
                self._ollama = ollama
                self._use_ollama_package = True
                logger.info("Using ollama Python package")
            except ImportError:
                # Fall back to HTTP API
                import aiohttp
                self._use_ollama_package = False
                logger.info("Using Ollama HTTP API (ollama package not installed)")

        except ImportError:
            raise ImportError(
                "Ollama backend requires either 'ollama' package or 'aiohttp'. "
                "Install with: pip install ollama  OR  pip install aiohttp"
            )

    def _init_huggingface(self):
        """Initialize HuggingFace backend"""
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                pipeline
            )
            import torch

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path or self.model
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path or self.model,
                torch_dtype=torch.float16 if "cuda" in self.device else torch.float32,
                device_map=self.device if "cuda" in self.device else None
            )

            if "cuda" not in self.device and "mps" not in self.device:
                self._model = self._model.to(self.device)

            logger.info(f"Loaded HuggingFace model: {self.model}")

        except ImportError:
            raise ImportError(
                "HuggingFace backend requires 'transformers' and 'torch'. "
                "Install with: pip install transformers torch"
            )

    def _init_llamacpp(self):
        """Initialize llama.cpp backend"""
        try:
            from llama_cpp import Llama

            if not self.model_path:
                raise ValueError("model_path is required for llama.cpp backend")

            self._llama = Llama(
                model_path=self.model_path,
                n_ctx=4096,  # Context window
                n_gpu_layers=-1 if "cuda" in self.device else 0
            )

            logger.info(f"Loaded llama.cpp model from: {self.model_path}")

        except ImportError:
            raise ImportError(
                "llama.cpp backend requires 'llama-cpp-python'. "
                "Install with: pip install llama-cpp-python"
            )

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate chat completion using local model"""

        if self.backend == "ollama":
            return await self._generate_ollama(
                messages, temperature, max_tokens, tools, **kwargs
            )
        elif self.backend == "huggingface":
            return await self._generate_huggingface(
                messages, temperature, max_tokens, **kwargs
            )
        elif self.backend in ["llama.cpp", "llamacpp"]:
            return await self._generate_llamacpp(
                messages, temperature, max_tokens, **kwargs
            )

    async def _generate_ollama(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        tools: Optional[List[Dict[str, Any]]],
        **kwargs
    ) -> LLMResponse:
        """Generate using Ollama"""

        if self._use_ollama_package:
            # Use ollama package
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._ollama.chat(
                    model=self.model,
                    messages=messages,
                    options={
                        "temperature": temperature,
                        "num_predict": max_tokens or -1,
                    },
                    tools=tools,
                    **kwargs
                )
            )

            content = response.get("message", {}).get("content", "")
            tool_calls = response.get("message", {}).get("tool_calls")

            return LLMResponse(
                content=content,
                tokens_used=response.get("eval_count", 0) + response.get("prompt_eval_count", 0),
                prompt_tokens=response.get("prompt_eval_count", 0),
                completion_tokens=response.get("eval_count", 0),
                model=self.model,
                finish_reason=response.get("done_reason", "stop"),
                metadata={
                    "backend": "ollama",
                    "tool_calls": tool_calls
                }
            )
        else:
            # Use HTTP API
            import aiohttp

            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                }
            }

            if max_tokens:
                payload["options"]["num_predict"] = max_tokens

            if tools:
                payload["tools"] = tools

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/chat",
                    json=payload
                ) as resp:
                    response = await resp.json()

            content = response.get("message", {}).get("content", "")

            return LLMResponse(
                content=content,
                tokens_used=response.get("eval_count", 0) + response.get("prompt_eval_count", 0),
                prompt_tokens=response.get("prompt_eval_count", 0),
                completion_tokens=response.get("eval_count", 0),
                model=self.model,
                finish_reason=response.get("done_reason", "stop"),
                metadata={"backend": "ollama"}
            )

    async def _generate_huggingface(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs
    ) -> LLMResponse:
        """Generate using HuggingFace"""
        import torch

        # Convert messages to prompt
        prompt = self._messages_to_prompt(messages)

        # Tokenize
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate
        loop = asyncio.get_event_loop()
        with torch.no_grad():
            outputs = await loop.run_in_executor(
                None,
                lambda: self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens or 512,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    top_p=kwargs.get("top_p", 0.9),
                    pad_token_id=self._tokenizer.eos_token_id
                )
            )

        # Decode
        generated_text = self._tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        prompt_tokens = inputs['input_ids'].shape[1]
        completion_tokens = outputs.shape[1] - prompt_tokens

        return LLMResponse(
            content=generated_text,
            tokens_used=prompt_tokens + completion_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.model,
            finish_reason="stop",
            metadata={"backend": "huggingface"}
        )

    async def _generate_llamacpp(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs
    ) -> LLMResponse:
        """Generate using llama.cpp"""

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._llama.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens or 512,
                top_p=kwargs.get("top_p", 0.9)
            )
        )

        choice = response["choices"][0]
        content = choice["message"]["content"]

        return LLMResponse(
            content=content,
            tokens_used=response["usage"]["total_tokens"],
            prompt_tokens=response["usage"]["prompt_tokens"],
            completion_tokens=response["usage"]["completion_tokens"],
            model=self.model,
            finish_reason=choice["finish_reason"],
            metadata={"backend": "llama.cpp"}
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
        """Generate embeddings using local model"""

        if self.backend == "ollama":
            return await self._embed_ollama(texts, **kwargs)
        elif self.backend == "huggingface":
            return await self._embed_huggingface(texts, **kwargs)
        else:
            raise NotImplementedError(
                f"Embeddings not implemented for backend: {self.backend}. "
                "Use Ollama or HuggingFace with sentence-transformers."
            )

    async def _embed_ollama(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using Ollama"""

        if self._use_ollama_package:
            loop = asyncio.get_event_loop()
            embeddings = []

            for text in texts:
                response = await loop.run_in_executor(
                    None,
                    lambda: self._ollama.embeddings(
                        model=self.embedding_model,
                        prompt=text
                    )
                )
                embeddings.append(response.get("embedding", []))

            return embeddings
        else:
            # Use HTTP API
            import aiohttp
            embeddings = []

            async with aiohttp.ClientSession() as session:
                for text in texts:
                    payload = {
                        "model": self.embedding_model,
                        "prompt": text
                    }

                    async with session.post(
                        f"{self.base_url}/api/embeddings",
                        json=payload
                    ) as resp:
                        response = await resp.json()
                        embeddings.append(response.get("embedding", []))

            return embeddings

    async def _embed_huggingface(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using HuggingFace sentence-transformers"""
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            # Load embedding model (or use current model if it's an embedding model)
            if not hasattr(self, '_embedding_model'):
                self._embedding_model = SentenceTransformer(
                    self.embedding_model,
                    device=self.device
                )

            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None,
                lambda: self._embedding_model.encode(texts, convert_to_numpy=True)
            )

            return embeddings.tolist()

        except ImportError:
            raise ImportError(
                "HuggingFace embeddings require 'sentence-transformers'. "
                "Install with: pip install sentence-transformers"
            )

    def _messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to a single prompt string"""
        prompt_parts = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")

        prompt_parts.append("Assistant:")
        return "\n\n".join(prompt_parts)

    def count_tokens(self, text: str) -> int:
        """Count tokens"""
        if self.backend == "huggingface" and hasattr(self, '_tokenizer'):
            return len(self._tokenizer.encode(text))
        else:
            # Approximation: ~4 characters per token
            return len(text) // 4


# Example usage documentation
"""
Example configurations:

1. Ollama (easiest setup):
   ```python
   provider = LocalLLMProvider(
       model="llama2",  # or "mistral", "phi", etc.
       backend="ollama"
   )
   ```

2. HuggingFace:
   ```python
   provider = LocalLLMProvider(
       model="meta-llama/Llama-2-7b-chat-hf",
       backend="huggingface",
       device="cuda"  # or "cpu"
   )
   ```

3. llama.cpp:
   ```python
   provider = LocalLLMProvider(
       model="llama-2-7b",
       backend="llama.cpp",
       model_path="/path/to/model.gguf",
       device="cuda"
   )
   ```

Setup Instructions:

Ollama:
1. Install Ollama: https://ollama.ai
2. Pull a model: `ollama pull llama2`
3. Use in LLM-Systems (will auto-connect to localhost:11434)

HuggingFace:
1. Install: `pip install transformers torch`
2. Download model or use HF hub identifier
3. May require HuggingFace login for gated models

llama.cpp:
1. Install: `pip install llama-cpp-python`
2. Download a .gguf model file
3. Provide path to model file
"""
