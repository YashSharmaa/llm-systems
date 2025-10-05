"""
Advanced memory strategies for multi-agent systems

Implements:
- Episodic memory (event-based memory of experiences)
- Semantic memory (factual knowledge)
- Procedural memory (skills and procedures)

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
from datetime import datetime
import json
import asyncio

logger = logging.getLogger(__name__)


class EpisodicMemory:
    """
    Episodic memory stores experiences and events with temporal context

    This memory type records:
    - What happened
    - When it happened
    - Where it happened (context)
    - Who was involved
    - Emotional/importance weighting
    """

    def __init__(self, max_episodes: int = 1000):
        """
        Initialize episodic memory

        Args:
            max_episodes: Maximum number of episodes to store
        """
        self.episodes: List[Dict[str, Any]] = []
        self.max_episodes = max_episodes
        logger.info("Initialized EpisodicMemory")

    async def add_episode(
        self,
        event: str,
        context: Optional[Dict[str, Any]] = None,
        participants: Optional[List[str]] = None,
        importance: float = 0.5,
        timestamp: Optional[datetime] = None
    ) -> str:
        """
        Add an episode to memory

        Args:
            event: Description of what happened
            context: Contextual information
            participants: List of agents/entities involved
            importance: Importance weight (0.0-1.0)
            timestamp: When the event occurred

        Returns:
            Episode ID
        """
        episode_id = f"episode_{len(self.episodes)}"

        episode = {
            "id": episode_id,
            "event": event,
            "context": context or {},
            "participants": participants or [],
            "importance": importance,
            "timestamp": timestamp or datetime.now(),
            "access_count": 0,
            "last_accessed": None
        }

        self.episodes.append(episode)

        # Prune if over limit
        if len(self.episodes) > self.max_episodes:
            self._prune_episodes()

        logger.debug(f"Added episode: {episode_id}")
        return episode_id

    async def recall(
        self,
        query: Optional[str] = None,
        context_filter: Optional[Dict[str, Any]] = None,
        participant_filter: Optional[str] = None,
        time_range: Optional[tuple] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Recall episodes from memory

        Args:
            query: Query string to match against events
            context_filter: Filter by context attributes
            participant_filter: Filter by participant
            time_range: Tuple of (start_time, end_time)
            top_k: Number of top episodes to return

        Returns:
            List of matching episodes
        """
        filtered = self.episodes.copy()

        # Filter by query
        if query:
            filtered = [e for e in filtered if query.lower() in e["event"].lower()]

        # Filter by context
        if context_filter:
            filtered = [
                e for e in filtered
                if all(e["context"].get(k) == v for k, v in context_filter.items())
            ]

        # Filter by participant
        if participant_filter:
            filtered = [
                e for e in filtered
                if participant_filter in e["participants"]
            ]

        # Filter by time
        if time_range:
            start_time, end_time = time_range
            filtered = [
                e for e in filtered
                if start_time <= e["timestamp"] <= end_time
            ]

        # Sort by importance and recency
        filtered.sort(
            key=lambda e: (e["importance"], e["timestamp"]),
            reverse=True
        )

        # Update access counts
        for episode in filtered[:top_k]:
            episode["access_count"] += 1
            episode["last_accessed"] = datetime.now()

        return filtered[:top_k]

    def _prune_episodes(self) -> None:
        """Prune old, low-importance episodes"""
        # Remove episodes with lowest importance and oldest access
        self.episodes.sort(
            key=lambda e: (e["importance"], e["access_count"], e["timestamp"])
        )
        # Keep most important/accessed ones
        self.episodes = self.episodes[-(self.max_episodes - 100):]

        logger.debug("Pruned episodic memory")

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            "total_episodes": len(self.episodes),
            "max_episodes": self.max_episodes,
            "avg_importance": sum(e["importance"] for e in self.episodes) / len(self.episodes) if self.episodes else 0
        }


class SemanticMemory:
    """
    Semantic memory stores factual knowledge and concepts

    This memory type records:
    - Facts and knowledge
    - Relationships between concepts
    - Generalized information (not tied to specific events)
    - Organized by topics/categories
    """

    def __init__(self):
        """Initialize semantic memory"""
        self.facts: Dict[str, Dict[str, Any]] = {}
        self.relations: List[Dict[str, Any]] = []
        logger.info("Initialized SemanticMemory")

    async def add_fact(
        self,
        subject: str,
        predicate: str,
        object: Any,
        confidence: float = 1.0,
        source: Optional[str] = None
    ) -> str:
        """
        Add a fact to semantic memory

        Args:
            subject: The subject of the fact
            predicate: The relationship/property
            object: The value/object
            confidence: Confidence score (0.0-1.0)
            source: Source of this fact

        Returns:
            Fact ID
        """
        fact_id = f"{subject}:{predicate}"

        if subject not in self.facts:
            self.facts[subject] = {}

        self.facts[subject][predicate] = {
            "object": object,
            "confidence": confidence,
            "source": source,
            "timestamp": datetime.now(),
            "access_count": 0
        }

        logger.debug(f"Added fact: {subject} {predicate} {object}")
        return fact_id

    async def add_relation(
        self,
        subject: str,
        relation: str,
        object: str,
        properties: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a semantic relation

        Args:
            subject: Source entity
            relation: Type of relationship
            object: Target entity
            properties: Additional properties

        Returns:
            Relation ID
        """
        relation_id = f"rel_{len(self.relations)}"

        relation_data = {
            "id": relation_id,
            "subject": subject,
            "relation": relation,
            "object": object,
            "properties": properties or {},
            "timestamp": datetime.now()
        }

        self.relations.append(relation_data)

        logger.debug(f"Added relation: {subject} -{relation}-> {object}")
        return relation_id

    async def query(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Query semantic memory

        Args:
            subject: Filter by subject
            predicate: Filter by predicate

        Returns:
            List of matching facts
        """
        results = []

        if subject and predicate:
            # Specific query
            if subject in self.facts and predicate in self.facts[subject]:
                fact = self.facts[subject][predicate]
                fact["access_count"] += 1
                results.append({
                    "subject": subject,
                    "predicate": predicate,
                    **fact
                })
        elif subject:
            # All facts about subject
            if subject in self.facts:
                for pred, fact in self.facts[subject].items():
                    fact["access_count"] += 1
                    results.append({
                        "subject": subject,
                        "predicate": pred,
                        **fact
                    })
        elif predicate:
            # All facts with this predicate
            for subj, facts in self.facts.items():
                if predicate in facts:
                    fact = facts[predicate]
                    fact["access_count"] += 1
                    results.append({
                        "subject": subj,
                        "predicate": predicate,
                        **fact
                    })

        return results

    async def get_related(
        self,
        entity: str,
        relation_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get entities related to given entity

        Args:
            entity: Entity to find relations for
            relation_type: Optional filter by relation type

        Returns:
            List of related entities with relations
        """
        related = []

        for rel in self.relations:
            if rel["subject"] == entity:
                if not relation_type or rel["relation"] == relation_type:
                    related.append(rel)
            elif rel["object"] == entity:
                if not relation_type or rel["relation"] == relation_type:
                    # Reverse relation
                    related.append({
                        **rel,
                        "reversed": True
                    })

        return related

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            "total_facts": sum(len(facts) for facts in self.facts.values()),
            "total_subjects": len(self.facts),
            "total_relations": len(self.relations)
        }


class ProceduralMemory:
    """
    Procedural memory stores skills, procedures, and how-to knowledge

    This memory type records:
    - Step-by-step procedures
    - Skills and their proficiency
    - Patterns and heuristics learned from experience
    - Conditional logic (if-then rules)
    """

    def __init__(self):
        """Initialize procedural memory"""
        self.procedures: Dict[str, Dict[str, Any]] = {}
        self.skills: Dict[str, float] = {}  # skill_name -> proficiency
        self.patterns: List[Dict[str, Any]] = []
        logger.info("Initialized ProceduralMemory")

    async def add_procedure(
        self,
        name: str,
        steps: List[str],
        preconditions: Optional[List[str]] = None,
        postconditions: Optional[List[str]] = None,
        parameters: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a procedure to memory

        Args:
            name: Procedure name
            steps: List of steps
            preconditions: Conditions that must be true before execution
            postconditions: Expected outcomes
            parameters: Parameters the procedure accepts

        Returns:
            Procedure ID
        """
        procedure = {
            "name": name,
            "steps": steps,
            "preconditions": preconditions or [],
            "postconditions": postconditions or [],
            "parameters": parameters or {},
            "success_count": 0,
            "failure_count": 0,
            "avg_execution_time": 0.0,
            "timestamp": datetime.now()
        }

        self.procedures[name] = procedure

        logger.debug(f"Added procedure: {name}")
        return name

    async def execute_procedure(
        self,
        name: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Retrieve a procedure for execution

        Args:
            name: Procedure name
            parameters: Runtime parameters

        Returns:
            Procedure details with parameters bound
        """
        if name not in self.procedures:
            raise ValueError(f"Procedure '{name}' not found")

        procedure = self.procedures[name].copy()
        procedure["bound_parameters"] = parameters or {}

        # Update access stats
        self.procedures[name]["last_accessed"] = datetime.now()

        return procedure

    async def record_execution(
        self,
        name: str,
        success: bool,
        execution_time: float
    ) -> None:
        """
        Record execution results

        Args:
            name: Procedure name
            success: Whether execution succeeded
            execution_time: Time taken
        """
        if name not in self.procedures:
            return

        procedure = self.procedures[name]

        if success:
            procedure["success_count"] += 1
        else:
            procedure["failure_count"] += 1

        # Update average execution time
        total_executions = procedure["success_count"] + procedure["failure_count"]
        procedure["avg_execution_time"] = (
            (procedure["avg_execution_time"] * (total_executions - 1) + execution_time)
            / total_executions
        )

    async def update_skill(
        self,
        skill_name: str,
        proficiency_delta: float
    ) -> float:
        """
        Update skill proficiency

        Args:
            skill_name: Name of the skill
            proficiency_delta: Change in proficiency

        Returns:
            New proficiency level
        """
        current = self.skills.get(skill_name, 0.0)
        new_proficiency = max(0.0, min(1.0, current + proficiency_delta))

        self.skills[skill_name] = new_proficiency

        logger.debug(f"Updated skill {skill_name}: {current:.2f} -> {new_proficiency:.2f}")
        return new_proficiency

    async def add_pattern(
        self,
        condition: str,
        action: str,
        context: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0
    ) -> str:
        """
        Add a learned pattern (if-then rule)

        Args:
            condition: When this is true
            action: Do this action
            context: Additional context
            confidence: Confidence in this pattern

        Returns:
            Pattern ID
        """
        pattern_id = f"pattern_{len(self.patterns)}"

        pattern = {
            "id": pattern_id,
            "condition": condition,
            "action": action,
            "context": context or {},
            "confidence": confidence,
            "applications": 0,
            "successes": 0,
            "timestamp": datetime.now()
        }

        self.patterns.append(pattern)

        logger.debug(f"Added pattern: IF {condition} THEN {action}")
        return pattern_id

    async def find_applicable_patterns(
        self,
        situation: str
    ) -> List[Dict[str, Any]]:
        """
        Find patterns applicable to a situation

        Args:
            situation: Current situation description

        Returns:
            List of applicable patterns
        """
        applicable = []

        for pattern in self.patterns:
            # Simple keyword matching
            if any(word in situation.lower() for word in pattern["condition"].lower().split()):
                applicable.append(pattern)

        # Sort by confidence and success rate
        applicable.sort(
            key=lambda p: (
                p["confidence"],
                p["successes"] / max(p["applications"], 1)
            ),
            reverse=True
        )

        return applicable

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            "total_procedures": len(self.procedures),
            "total_skills": len(self.skills),
            "total_patterns": len(self.patterns),
            "avg_skill_proficiency": sum(self.skills.values()) / len(self.skills) if self.skills else 0
        }


class HybridMemorySystem:
    """
    Integrated memory system combining all memory types

    Provides unified interface to episodic, semantic, and procedural memory
    """

    def __init__(
        self,
        vector_store: Optional[Any] = None,
        max_episodic: int = 1000,
        max_semantic: int = 500
    ):
        """
        Initialize hybrid memory system

        Args:
            vector_store: Optional vector store for semantic memory
            max_episodic: Maximum number of episodic memories
            max_semantic: Maximum number of semantic facts
        """
        self.episodic = EpisodicMemory(max_episodes=max_episodic)
        self.semantic = SemanticMemory()
        self.procedural = ProceduralMemory()
        self.vector_store = vector_store

        logger.info(
            f"Initialized HybridMemorySystem "
            f"(max_episodic={max_episodic}, max_semantic={max_semantic}, "
            f"vector_store={type(vector_store).__name__ if vector_store else 'None'})"
        )

    async def comprehensive_recall(
        self,
        query: str
    ) -> Dict[str, Any]:
        """
        Perform comprehensive recall across all memory types

        Args:
            query: Query string

        Returns:
            Dictionary with results from all memory types
        """
        logger.info(f"HybridMemorySystem: Starting comprehensive recall for query: '{query}'")

        # Query all memory types in parallel
        episodes_task = self.episodic.recall(query=query)
        semantic_task = self.semantic.query()
        patterns_task = self.procedural.find_applicable_patterns(query)

        episodes, semantic_facts, patterns = await asyncio.gather(
            episodes_task,
            semantic_task,
            patterns_task
        )

        logger.info(
            f"HybridMemorySystem: Recall complete "
            f"(episodes={len(episodes)}, facts={len(semantic_facts)}, patterns={len(patterns)})"
        )

        return {
            "episodes": episodes,
            "facts": semantic_facts,
            "patterns": patterns,
            "query": query,
            "timestamp": datetime.now()
        }

    def get_full_statistics(self) -> Dict[str, Any]:
        """Get statistics from all memory systems"""
        return {
            "episodic": self.episodic.get_statistics(),
            "semantic": self.semantic.get_statistics(),
            "procedural": self.procedural.get_statistics()
        }
