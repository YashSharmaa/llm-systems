"""
Multi-modal agent supporting vision, audio, and mixed inputs

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
import base64
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

from llmsystems.core.base_agent import BaseAgent
from llmsystems.core.message import AgentMessage, MessageType
from llmsystems.providers.base_provider import BaseLLMProvider

logger = logging.getLogger(__name__)


class MultiModalAgent(BaseAgent):
    """
    Agent that can process multiple modalities: text, images, audio

    Supports:
    - Vision models (GPT-4V, Gemini Pro Vision, etc.)
    - Audio transcription
    - Image understanding and description
    - Mixed-modality reasoning
    """

    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        role: str = "multimodal assistant",
        llm_provider: Optional[BaseLLMProvider] = None,
        tools: Optional[List[Any]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize multimodal agent

        Args:
            agent_id: Unique identifier
            name: Human-readable name
            role: Role description
            llm_provider: LLM provider (must support multimodal)
            tools: List of tools
            system_prompt: System prompt
            **kwargs: Additional config
        """
        super().__init__(
            agent_id=agent_id,
            name=name,
            llm_provider=llm_provider,
            tools=tools,
            **kwargs
        )

        self.role = role
        self.system_prompt = system_prompt or self._default_system_prompt()

        logger.info(f"Initialized MultiModalAgent '{self.name}' with role '{self.role}'")

    def _default_system_prompt(self) -> str:
        """Generate default system prompt"""
        return f"""You are a multimodal AI agent with the role: {self.role}

Your capabilities:
- Understand and analyze images
- Process text, images, and mixed content
- Describe visual content in detail
- Answer questions about images
- Extract information from visual data
- Reason across multiple modalities

When analyzing images:
1. Describe what you see clearly and objectively
2. Identify key objects, people, text, and context
3. Answer specific questions about the image content
4. Provide insights based on visual information

Be thorough, accurate, and helpful in your multimodal responses.
"""

    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Process an incoming message (can contain multimodal content)

        Args:
            message: The message to process

        Returns:
            Response message
        """
        logger.debug(f"MultiModalAgent {self.name} processing message type {message.message_type}")

        try:
            if message.message_type == MessageType.REQUEST:
                # Process multimodal task
                result = await self._process_multimodal_task(message.content)

                return message.reply(
                    content=result,
                    message_type=MessageType.RESULT
                )

            else:
                logger.warning(
                    f"MultiModalAgent {self.name} received unexpected message type: "
                    f"{message.message_type}"
                )
                return None

        except Exception as e:
            logger.error(f"Error processing message in {self.name}: {e}", exc_info=True)
            return message.reply(
                content={"error": str(e)},
                message_type=MessageType.ERROR
            )

    async def _process_multimodal_task(self, task: Union[str, Dict[str, Any]]) -> str:
        """
        Process a multimodal task

        Args:
            task: Task description (can be string or dict with images/audio)

        Returns:
            Result string
        """
        if not self.llm_provider:
            raise ValueError(f"No LLM provider configured for agent {self.name}")

        # Build messages array
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]

        # Handle different task formats
        if isinstance(task, str):
            # Simple text task
            messages.append({"role": "user", "content": task})

        elif isinstance(task, dict):
            # Multimodal task with images/audio
            content_parts = []

            # Add text if present
            if "text" in task:
                content_parts.append({"type": "text", "text": task["text"]})

            # Add images if present
            if "images" in task:
                for image in task["images"]:
                    if isinstance(image, str):
                        # Image path or URL
                        image_data = await self._load_image(image)
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {"url": image_data}
                        })
                    elif isinstance(image, dict):
                        # Pre-formatted image data
                        content_parts.append(image)

            # Add audio if present (transcribe first)
            if "audio" in task:
                transcription = await self._transcribe_audio(task["audio"])
                content_parts.append({
                    "type": "text",
                    "text": f"[Audio transcription: {transcription}]"
                })

            messages.append({"role": "user", "content": content_parts})

        # Get LLM response
        response = await self.llm_provider.generate_chat(
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )

        return response.content

    async def _load_image(self, image_source: str) -> str:
        """
        Load image from file or URL and encode as base64 data URL

        Args:
            image_source: File path or URL

        Returns:
            Base64 encoded data URL
        """
        try:
            # Check if it's a URL
            if image_source.startswith("http://") or image_source.startswith("https://"):
                # Return URL directly for remote images
                return image_source

            # Load from file
            image_path = Path(image_source)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_source}")

            # Read and encode
            with open(image_path, "rb") as f:
                image_data = f.read()

            # Determine MIME type
            ext = image_path.suffix.lower()
            mime_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".webp": "image/webp"
            }
            mime_type = mime_types.get(ext, "image/jpeg")

            # Encode as base64 data URL
            base64_data = base64.b64encode(image_data).decode('utf-8')
            return f"data:{mime_type};base64,{base64_data}"

        except Exception as e:
            logger.error(f"Error loading image {image_source}: {e}")
            raise

    async def _transcribe_audio(self, audio_source: str) -> str:
        """
        Transcribe audio file using Whisper

        Args:
            audio_source: Audio file path

        Returns:
            Transcription text
        """
        try:
            # Import Whisper tool
            from llmsystems.tools.whisper_transcription import WhisperTranscriptionTool

            # Initialize transcription tool (will use env vars for API key)
            transcriber = WhisperTranscriptionTool()

            # Transcribe audio
            transcription = await transcriber.run(audio_source)
            logger.info(f"Audio transcribed successfully: {len(transcription)} chars")
            return transcription

        except ImportError:
            logger.warning("Whisper tool not available, using placeholder")
            return "[Audio transcription requires WhisperTranscriptionTool]"
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return f"[Audio transcription failed: {str(e)}]"

    async def analyze_image(self, image_path: str, query: Optional[str] = None) -> str:
        """
        Analyze an image and answer questions about it

        Args:
            image_path: Path to image file
            query: Optional specific question about the image

        Returns:
            Analysis or answer
        """
        task = {
            "text": query or "Describe this image in detail.",
            "images": [image_path]
        }

        return await self._process_multimodal_task(task)

    async def compare_images(self, image1_path: str, image2_path: str, question: Optional[str] = None) -> str:
        """
        Compare two images

        Args:
            image1_path: Path to first image
            image2_path: Path to second image
            question: Optional specific question

        Returns:
            Comparison analysis
        """
        task = {
            "text": question or "Compare these two images. What are the similarities and differences?",
            "images": [image1_path, image2_path]
        }

        return await self._process_multimodal_task(task)

    async def extract_text_from_image(self, image_path: str) -> str:
        """
        Extract text from an image (OCR)

        Args:
            image_path: Path to image

        Returns:
            Extracted text
        """
        task = {
            "text": "Extract and transcribe all text visible in this image.",
            "images": [image_path]
        }

        return await self._process_multimodal_task(task)
