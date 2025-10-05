"""
Whisper Audio Transcription Tool

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, Optional
from pathlib import Path
import os

from llmsystems.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class WhisperTranscriptionTool(BaseTool):
    """
    Audio transcription using OpenAI Whisper API

    Supports:
    - Multiple audio formats (mp3, mp4, mpeg, mpga, m4a, wav, webm)
    - Multiple languages with auto-detection
    - Timestamps and word-level details
    - Translation to English
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "whisper-1",
        language: Optional[str] = None,
        use_azure: bool = False,
        azure_endpoint: Optional[str] = None,
        azure_deployment: Optional[str] = None,
    ):
        """
        Initialize Whisper transcription tool

        Args:
            api_key: OpenAI API key (or Azure key)
            model: Whisper model to use
            language: Optional language code (ISO-639-1)
            use_azure: Use Azure OpenAI Whisper endpoint
            azure_endpoint: Azure OpenAI endpoint
            azure_deployment: Azure Whisper deployment name
        """
        super().__init__(
            name="WhisperTranscription",
            description="Transcribe audio files to text using OpenAI Whisper"
        )

        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_KEY")
        self.model = model
        self.language = language
        self.use_azure = use_azure
        self.azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.azure_deployment = azure_deployment or os.getenv("AZURE_WHISPER_DEPLOYMENT", "whisper")

        if not self.api_key:
            raise ValueError(
                "API key required. Set OPENAI_API_KEY or AZURE_OPENAI_KEY environment variable"
            )

        # Initialize client
        self._initialize_client()

        logger.info(f"Initialized WhisperTranscriptionTool (Azure: {use_azure})")

    def _initialize_client(self):
        """Initialize OpenAI or Azure OpenAI client"""
        try:
            if self.use_azure:
                from openai import AzureOpenAI
                if not self.azure_endpoint:
                    raise ValueError("Azure endpoint required when use_azure=True")

                self.client = AzureOpenAI(
                    api_key=self.api_key,
                    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                    azure_endpoint=self.azure_endpoint
                )
            else:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)

        except ImportError:
            raise ImportError(
                "openai package not installed. Install with: pip install openai"
            )

    async def run(self, input_data: Any, **kwargs) -> str:
        """
        Transcribe audio file

        Args:
            input_data: Path to audio file or dict with 'file_path'
            **kwargs: Additional parameters:
                - prompt: Optional context/prompt
                - temperature: Sampling temperature (0-1)
                - response_format: 'json', 'text', 'srt', 'verbose_json', 'vtt'
                - timestamp_granularities: ['word', 'segment']

        Returns:
            Transcription text
        """
        # Parse input
        if isinstance(input_data, dict):
            file_path = input_data.get("file_path")
            prompt = input_data.get("prompt", kwargs.get("prompt"))
            temperature = input_data.get("temperature", kwargs.get("temperature", 0))
            response_format = input_data.get("response_format", kwargs.get("response_format", "text"))
        else:
            file_path = str(input_data)
            prompt = kwargs.get("prompt")
            temperature = kwargs.get("temperature", 0)
            response_format = kwargs.get("response_format", "text")

        # Validate file
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        logger.info(f"Transcribing audio: {file_path.name}")

        try:
            # Open audio file
            with open(file_path, "rb") as audio_file:
                # Transcribe
                params = {
                    "file": audio_file,
                    "model": self.azure_deployment if self.use_azure else self.model,
                    "response_format": response_format,
                    "temperature": temperature,
                }

                if self.language:
                    params["language"] = self.language

                if prompt:
                    params["prompt"] = prompt

                # Call API
                transcription = self.client.audio.transcriptions.create(**params)

                # Parse response
                if response_format == "text":
                    result = transcription
                elif response_format in ["json", "verbose_json"]:
                    result = transcription.text
                else:
                    result = str(transcription)

                logger.info(f"Transcription completed: {len(result)} chars")
                return result

        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            raise

    async def translate_to_english(self, file_path: str, **kwargs) -> str:
        """
        Translate audio to English (regardless of source language)

        Args:
            file_path: Path to audio file
            **kwargs: Additional parameters

        Returns:
            English translation
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        logger.info(f"Translating audio to English: {file_path.name}")

        try:
            with open(file_path, "rb") as audio_file:
                translation = self.client.audio.translations.create(
                    file=audio_file,
                    model=self.azure_deployment if self.use_azure else self.model,
                    response_format=kwargs.get("response_format", "text"),
                )

                result = translation if isinstance(translation, str) else translation.text
                logger.info(f"Translation completed: {len(result)} chars")
                return result

        except Exception as e:
            logger.error(f"Error translating audio: {e}")
            raise

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get parameters schema for function calling"""
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to audio file (mp3, mp4, wav, etc.)"
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional context to guide transcription"
                },
                "language": {
                    "type": "string",
                    "description": "ISO-639-1 language code (e.g., 'en', 'es', 'fr')"
                },
                "response_format": {
                    "type": "string",
                    "enum": ["text", "json", "srt", "verbose_json", "vtt"],
                    "description": "Output format"
                },
                "temperature": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Sampling temperature"
                }
            },
            "required": ["file_path"]
        }
