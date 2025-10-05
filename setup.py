"""
LLM-Systems: A Hierarchical Multi-Agent LLM System Architecture

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
License: MIT
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="llm-systems",
    version="0.1.0",
    author="Yash Sharma",
    author_email="yash.sharma.contact@gmail.com",
    description="A hierarchical multi-agent LLM system architecture for building scalable AI applications",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yashsharma/llm-systems",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    python_requires=">=3.9",
    install_requires=[
        "openai>=1.50.0",
        "anthropic>=0.18.0",
        "google-generativeai>=0.7.0",
        "cohere>=5.0.0",
        "langchain>=0.2.0",
        "langgraph>=0.2.0",
        "langchain-openai>=0.1.0",
        "langchain-anthropic>=0.1.0",
        "langchain-google-genai>=1.0.0",
        "langchain-cohere>=0.1.0",
        "langchain-community>=0.2.0",
        "pydantic>=2.7.0",
        "pyyaml>=6.0.1",
        "requests>=2.31.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "click>=8.1.7",
        "rich>=13.7.0",
        "typer>=0.12.0",
        "opentelemetry-api>=1.24.0",
        "opentelemetry-sdk>=1.24.0",
        "opentelemetry-instrumentation>=0.45b0",
        "opentelemetry-instrumentation-fastapi>=0.45b0",
        "opentelemetry-exporter-otlp>=1.24.0",
        "chromadb>=0.4.24",
        "tiktoken>=0.7.0",
        "python-dotenv>=1.0.0",
        "aiohttp>=3.9.0",
        "httpx>=0.27.0",
        "numpy>=1.26.0",
        "ddgs>=6.0.0",
        "mcp>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.2.0",
            "pytest-asyncio>=0.23.0",
            "pytest-cov>=5.0.0",
            "pytest-timeout>=2.3.0",
            "black>=24.4.0",
            "ruff>=0.4.0",
            "mypy>=1.10.0",
        ],
        "messaging": [
            "nats-py>=2.7.0",
            "aiokafka>=0.10.0",
            "confluent-kafka>=2.3.0",
        ],
        "orchestration": [
            "ray[default]>=2.30.0",
            "temporalio>=1.6.0",
        ],
        "process-mining": [
            "pm4py>=2.7.11",
            "pandas>=2.2.0",
            "networkx>=3.2.0",
        ],
        "vector-stores": [
            "pgvector>=0.2.5",
            "redis>=5.0.0",
            "qdrant-client>=1.9.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "llmsys=llmsystems.cli.main:cli",
        ],
    },
)
