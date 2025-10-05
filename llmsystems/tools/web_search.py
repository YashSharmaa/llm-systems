"""
Web search tool - Powered by DuckDuckGo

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
import asyncio

from llmsystems.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class WebSearchTool(BaseTool):
    """
    Tool for searching the web using DuckDuckGo

    Features:
    - No API key required
    - Privacy-focused search
    - Async execution
    - Formatted results

    Can be extended with:
    - Bing Search API
    - Google Custom Search API
    - SerpAPI
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        search_engine: str = "duckduckgo",
        bing_key: Optional[str] = None
    ):
        """
        Initialize web search tool

        Args:
            api_key: API key for search service (for Bing/Google)
            search_engine: Which search engine to use ('duckduckgo', 'bing')
            bing_key: Bing API key if using Bing search
        """
        super().__init__(
            name="WebSearch",
            description="Search the web for information. Input should be a search query string."
        )

        self.search_engine = search_engine
        self.api_key = api_key or os.getenv("SEARCH_API_KEY")
        self.bing_key = bing_key or os.getenv("BING_SEARCH_KEY")

    async def run(self, input_data: Any, **kwargs) -> str:
        """
        Execute web search

        Args:
            input_data: Search query
            **kwargs: Additional parameters (max_results, etc.)

        Returns:
            Search results as formatted string
        """
        query = str(input_data)
        max_results = kwargs.get("max_results", 5)

        logger.info(f"Performing web search for: {query}")

        if self.search_engine == "duckduckgo":
            return await self._duckduckgo_search(query, max_results)
        elif self.search_engine == "bing" and self.bing_key:
            return await self._bing_search(query, max_results)
        else:
            return await self._duckduckgo_search(query, max_results)

    async def _duckduckgo_search(self, query: str, max_results: int) -> str:
        """
        Search using DuckDuckGo

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            Formatted search results
        """
        try:
            # Try to import from new package name first, then old package name
            try:
                from ddgs import DDGS
            except ImportError:
                try:
                    from duckduckgo_search import DDGS
                except ImportError:
                    logger.warning(
                        "ddgs not installed. "
                        "Install with: pip install ddgs"
                    )
                    return self._fallback_search(query)

            # Run search in executor to avoid blocking
            def search():
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=max_results))
                    return results

            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, search)

            if not results:
                return f"No results found for '{query}'"

            # Format results
            formatted_results = f"Search results for '{query}':\n\n"
            for i, result in enumerate(results, 1):
                formatted_results += f"{i}. **{result.get('title', 'No title')}**\n"
                formatted_results += f"   URL: {result.get('href', 'N/A')}\n"
                formatted_results += f"   {result.get('body', 'No description')}\n\n"

            return formatted_results

        except Exception as e:
            logger.error(f"Error in DuckDuckGo search: {e}")
            return f"Error performing search: {str(e)}"

    async def _bing_search(self, query: str, max_results: int) -> str:
        """
        Search using Bing Search API

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            Formatted search results
        """
        try:
            import aiohttp

            headers = {
                "Ocp-Apim-Subscription-Key": self.bing_key
            }
            params = {
                "q": query,
                "count": max_results,
                "mkt": "en-US"
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(
                    "https://api.bing.microsoft.com/v7.0/search",
                    headers=headers,
                    params=params
                ) as response:
                    data = await response.json()

            if "webPages" not in data or "value" not in data["webPages"]:
                return f"No results found for '{query}'"

            results = data["webPages"]["value"]
            formatted_results = f"Search results for '{query}':\n\n"

            for i, result in enumerate(results, 1):
                formatted_results += f"{i}. **{result.get('name', 'No title')}**\n"
                formatted_results += f"   URL: {result.get('url', 'N/A')}\n"
                formatted_results += f"   {result.get('snippet', 'No description')}\n\n"

            return formatted_results

        except Exception as e:
            logger.error(f"Error in Bing search: {e}")
            return f"Error performing Bing search: {str(e)}"

    def _fallback_search(self, query: str) -> str:
        """
        Fallback when no search engine is available

        Args:
            query: Search query

        Returns:
            Instruction message
        """
        return f"""Web search for '{query}' cannot be performed.

To enable web search, install ddgs:
    pip install ddgs

Or set up Bing Search API:
    1. Get API key from Azure Portal
    2. Set BING_SEARCH_KEY environment variable
    3. Initialize tool with search_engine='bing'

For now, please search manually or provide the information directly.
"""

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get parameters schema for function calling"""
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "max_results": {
                    "type": "number",
                    "description": "Maximum number of results to return",
                    "default": 5
                }
            },
            "required": ["query"]
        }
