"""
Blackboard - shared memory system for multi-agent collaboration

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field
import uuid
import logging

logger = logging.getLogger(__name__)


class BlackboardEntry(BaseModel):
    """A single entry on the blackboard"""
    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    author: str = Field(..., description="ID of the agent that created this entry")
    content: Any = Field(..., description="The content of the entry")
    entry_type: str = Field(default="general", description="Type of entry")
    tags: Set[str] = Field(default_factory=set, description="Tags for filtering")
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


class Blackboard:
    """
    Shared memory blackboard for agent collaboration.

    The blackboard serves as a central knowledge hub where agents can:
    - Post findings and intermediate results
    - Read what other agents have discovered
    - Coordinate on shared tasks
    - Maintain consistent context across the team
    """

    def __init__(self):
        """Initialize the blackboard"""
        self.entries: List[BlackboardEntry] = []
        self._lock = asyncio.Lock()
        self._subscribers: Dict[str, Set[str]] = {}  # tag -> agent_ids
        logger.info("Blackboard initialized")

    async def post(
        self,
        author: str,
        content: Any,
        entry_type: str = "general",
        tags: Optional[Set[str]] = None,
        **metadata
    ) -> str:
        """
        Post an entry to the blackboard

        Args:
            author: ID of the agent posting
            content: The content to post
            entry_type: Type of entry
            tags: Tags for categorization
            **metadata: Additional metadata

        Returns:
            ID of the created entry
        """
        async with self._lock:
            entry = BlackboardEntry(
                author=author,
                content=content,
                entry_type=entry_type,
                tags=tags or set(),
                metadata=metadata,
            )
            self.entries.append(entry)
            logger.info(
                f"Blackboard: Agent '{author}' posted entry (type={entry_type}, "
                f"tags={tags or 'none'}, total_entries={len(self.entries)})"
            )
            logger.debug(f"Entry content preview: {str(content)[:100]}...")
            return entry.entry_id

    async def read(
        self,
        entry_type: Optional[str] = None,
        tags: Optional[Set[str]] = None,
        author: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[BlackboardEntry]:
        """
        Read entries from the blackboard with optional filters

        Args:
            entry_type: Filter by entry type
            tags: Filter by tags (entries must have at least one matching tag)
            author: Filter by author
            since: Only return entries after this timestamp
            limit: Maximum number of entries to return

        Returns:
            List of matching entries
        """
        async with self._lock:
            filtered = self.entries.copy()

            if entry_type:
                filtered = [e for e in filtered if e.entry_type == entry_type]

            if tags:
                filtered = [e for e in filtered if e.tags.intersection(tags)]

            if author:
                filtered = [e for e in filtered if e.author == author]

            if since:
                filtered = [e for e in filtered if e.timestamp > since]

            # Sort by timestamp (newest first)
            filtered.sort(key=lambda e: e.timestamp, reverse=True)

            if limit:
                filtered = filtered[:limit]

            logger.info(
                f"Blackboard: Read {len(filtered)} entries from {len(self.entries)} total "
                f"(filters: type={entry_type}, tags={tags}, author={author}, since={since}, limit={limit})"
            )
            if filtered:
                logger.debug(f"Latest entry timestamp: {filtered[0].timestamp}")

            return filtered

    async def get_latest(self, n: int = 10) -> List[BlackboardEntry]:
        """
        Get the n most recent entries

        Args:
            n: Number of entries to return

        Returns:
            List of most recent entries
        """
        async with self._lock:
            sorted_entries = sorted(
                self.entries,
                key=lambda e: e.timestamp,
                reverse=True
            )
            return sorted_entries[:n]

    async def clear(self) -> None:
        """Clear all entries from the blackboard"""
        async with self._lock:
            self.entries = []
            logger.info("Blackboard cleared")

    async def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the blackboard state

        Returns:
            Dictionary with statistics
        """
        async with self._lock:
            types = {}
            authors = set()
            all_tags = set()

            for entry in self.entries:
                types[entry.entry_type] = types.get(entry.entry_type, 0) + 1
                authors.add(entry.author)
                all_tags.update(entry.tags)

            return {
                "total_entries": len(self.entries),
                "entry_types": types,
                "num_authors": len(authors),
                "authors": list(authors),
                "tags": list(all_tags),
            }

    async def subscribe(self, agent_id: str, tag: str) -> None:
        """
        Subscribe an agent to notifications for entries with a specific tag

        Args:
            agent_id: ID of the agent
            tag: Tag to watch
        """
        if tag not in self._subscribers:
            self._subscribers[tag] = set()
        self._subscribers[tag].add(agent_id)
        logger.debug(f"Agent {agent_id} subscribed to blackboard tag '{tag}'")

    def get_context_for_agent(
        self,
        agent_id: str,
        max_entries: int = 20
    ) -> str:
        """
        Get a formatted context string for an agent with recent relevant entries

        Args:
            agent_id: ID of the agent
            max_entries: Maximum entries to include

        Returns:
            Formatted string with blackboard context
        """
        recent = sorted(self.entries, key=lambda e: e.timestamp, reverse=True)
        recent = recent[:max_entries]

        if not recent:
            return "Blackboard is empty."

        context_lines = ["=== Shared Blackboard ==="]
        for entry in recent:
            timestamp_str = entry.timestamp.strftime("%H:%M:%S")
            context_lines.append(
                f"[{timestamp_str}] {entry.author} ({entry.entry_type}): "
                f"{entry.content}"
            )

        return "\n".join(context_lines)
