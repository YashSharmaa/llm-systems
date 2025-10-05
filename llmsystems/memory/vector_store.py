"""
Vector store for long-term semantic memory

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import uuid

from llmsystems.core.memory import BaseMemory, MemoryEntry

logger = logging.getLogger(__name__)


class VectorStore(BaseMemory):
    """Abstract base class for vector stores"""

    @abstractmethod
    async def add(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Add content to the vector store"""
        pass

    @abstractmethod
    async def query(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """Query the vector store for similar content"""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all entries"""
        pass


class ChromaVectorStore(VectorStore):
    """
    Vector store implementation using ChromaDB
    """

    def __init__(
        self,
        collection_name: str = "llm_systems",
        embedding_function: Optional[Any] = None,
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize ChromaDB vector store

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_function: Function to generate embeddings
            persist_directory: Directory to persist the database
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError(
                "ChromaDB not installed. Install with: pip install chromadb"
            )

        self.collection_name = collection_name
        self.embedding_function = embedding_function

        # Initialize ChromaDB client
        if persist_directory:
            self.client = chromadb.Client(
                Settings(
                    persist_directory=persist_directory,
                    anonymized_telemetry=False,
                )
            )
        else:
            self.client = chromadb.Client()

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "LLM-Systems knowledge base"}
        )

        logger.info(f"Initialized ChromaVectorStore with collection '{collection_name}'")

    async def add(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add content to the vector store

        Args:
            content: Text content to add
            metadata: Optional metadata

        Returns:
            ID of the added document
        """
        doc_id = str(uuid.uuid4())

        self.collection.add(
            documents=[content],
            metadatas=[metadata or {}],
            ids=[doc_id]
        )

        logger.debug(f"Added document {doc_id} to vector store")
        return doc_id

    async def add_batch(
        self,
        contents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add multiple documents at once

        Args:
            contents: List of text contents
            metadatas: Optional list of metadata dicts

        Returns:
            List of document IDs
        """
        doc_ids = [str(uuid.uuid4()) for _ in contents]

        self.collection.add(
            documents=contents,
            metadatas=metadatas or [{} for _ in contents],
            ids=doc_ids
        )

        logger.debug(f"Added {len(contents)} documents to vector store")
        return doc_ids

    async def query(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        Query the vector store for similar content

        Args:
            query: Query string
            top_k: Number of results to return
            filters: Optional metadata filters

        Returns:
            List of similar memory entries
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filters,
        )

        entries = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else None

                entry = MemoryEntry(
                    content=doc,
                    metadata={
                        **metadata,
                        "distance": distance,
                        "id": results["ids"][0][i] if results["ids"] else None,
                    }
                )
                entries.append(entry)

        logger.debug(f"Query returned {len(entries)} results")
        return entries

    async def clear(self) -> None:
        """Clear all documents from the collection"""
        # Delete and recreate collection
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "LLM-Systems knowledge base"}
        )
        logger.info(f"Cleared vector store collection '{self.collection_name}'")

    def get_count(self) -> int:
        """Get the number of documents in the collection"""
        return self.collection.count()

    async def delete(self, doc_id: str) -> None:
        """
        Delete a document by ID

        Args:
            doc_id: ID of the document to delete
        """
        self.collection.delete(ids=[doc_id])
        logger.debug(f"Deleted document {doc_id} from vector store")


class InMemoryVectorStore(VectorStore):
    """
    Simple in-memory vector store for testing/development.
    Uses basic string matching instead of embeddings.
    """

    def __init__(self):
        """Initialize in-memory store"""
        self.documents: Dict[str, Dict[str, Any]] = {}
        logger.info("Initialized InMemoryVectorStore")

    async def add(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Add content to the store"""
        doc_id = str(uuid.uuid4())
        self.documents[doc_id] = {
            "content": content,
            "metadata": metadata or {}
        }
        logger.info(f"Added document {doc_id} to InMemoryVectorStore (total: {len(self.documents)})")
        logger.debug(f"Document content preview: {content[:100]}...")
        return doc_id

    async def query(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        Query using simple keyword matching

        Args:
            query: Query string
            top_k: Number of results
            filters: Metadata filters (not implemented)

        Returns:
            List of matching entries
        """
        logger.info(f"Querying InMemoryVectorStore: '{query}' (top_k={top_k})")

        # Simple keyword-based search
        query_lower = query.lower()
        matches = []

        for doc_id, doc_data in self.documents.items():
            content = doc_data["content"]
            # Count matching words
            score = sum(
                1 for word in query_lower.split()
                if word in content.lower()
            )

            if score > 0:
                matches.append((score, doc_id, doc_data))

        # Sort by score and take top_k
        matches.sort(reverse=True, key=lambda x: x[0])
        matches = matches[:top_k]

        # Convert to MemoryEntry
        entries = []
        for score, doc_id, doc_data in matches:
            entry = MemoryEntry(
                content=doc_data["content"],
                metadata={
                    **doc_data["metadata"],
                    "score": score,
                    "id": doc_id,
                }
            )
            entries.append(entry)

        logger.info(f"Query returned {len(entries)} results from {len(self.documents)} total documents")
        if entries:
            logger.debug(f"Top result score: {entries[0].metadata.get('score', 0)}")

        return entries

    async def clear(self) -> None:
        """Clear all documents"""
        count = len(self.documents)
        self.documents = {}
        logger.info(f"Cleared InMemoryVectorStore ({count} documents removed)")

    # Compatibility methods for LangChain-style API
    async def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add multiple texts to the vector store (LangChain-compatible API)

        Args:
            texts: List of text contents to add
            metadatas: Optional list of metadata dicts
            ids: Optional list of document IDs (if None, will generate UUIDs)

        Returns:
            List of document IDs
        """
        logger.info(f"Adding {len(texts)} texts to InMemoryVectorStore")

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        if metadatas is None:
            metadatas = [{} for _ in texts]

        for i, text in enumerate(texts):
            doc_id = ids[i]
            metadata = metadatas[i] if i < len(metadatas) else {}

            self.documents[doc_id] = {
                "content": text,
                "metadata": metadata
            }
            logger.debug(f"Added document {doc_id}: {text[:50]}...")

        logger.info(f"Successfully added {len(texts)} documents (total: {len(self.documents)})")
        return ids

    async def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[MemoryEntry]:
        """
        Search for similar documents (LangChain-compatible API)

        Args:
            query: Query string
            k: Number of results to return
            filter: Optional metadata filter

        Returns:
            List of similar memory entries
        """
        logger.info(f"Similarity search in InMemoryVectorStore: '{query}' (k={k})")
        return await self.query(query=query, top_k=k, filters=filter)
