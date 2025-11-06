"""ChromaDB wrapper for vector storage and retrieval operations."""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import uuid

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from src.config import settings
from src.embedding_service import embedding_service

logger = logging.getLogger(__name__)


class VectorStore:
    """Wrapper for ChromaDB operations with persistent storage."""
    
    def __init__(self, collection_name: Optional[str] = None):
        """
        Initialize ChromaDB client and collection.
        
        Args:
            collection_name: Name of the collection (defaults to config value)
        """
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.client = None
        self.collection = None
        self._initialize_client()
        self._get_or_create_collection()
    
    def _initialize_client(self) -> None:
        """Initialize ChromaDB client with persistent storage."""
        try:
            db_path = Path(settings.CHROMA_DB_PATH)
            db_path.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Initializing ChromaDB at: {db_path}")
            
            self.client = chromadb.PersistentClient(
                path=str(db_path),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            logger.info("ChromaDB client initialized successfully")
        
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise RuntimeError(f"Could not initialize ChromaDB: {e}") from e
    
    def _get_or_create_collection(self) -> None:
        """Get existing collection or create a new one."""
        try:
            # Use a custom embedding function that uses our embedding service
            embedding_func = embedding_functions.DefaultEmbeddingFunction()
            
            # Try to get existing collection
            try:
                self.collection = self.client.get_collection(
                    name=self.collection_name,
                    embedding_function=embedding_func
                )
                logger.info(f"Retrieved existing collection: {self.collection_name}")
            except Exception:
                # Collection doesn't exist, create it
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    embedding_function=embedding_func,
                    metadata={"description": "Business rules collection"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
        
        except Exception as e:
            logger.error(f"Failed to get/create collection: {e}")
            raise RuntimeError(f"Could not access collection: {e}") from e
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to the collection.
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dictionaries
            ids: Optional list of unique IDs (generated if not provided)
        
        Returns:
            List of document IDs
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        if len(documents) != len(metadatas):
            raise ValueError("Documents and metadatas must have the same length")
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        if len(ids) != len(documents):
            raise ValueError("IDs must have the same length as documents")
        
        try:
            # Ensure all metadata values are serializable
            clean_metadatas = []
            for meta in metadatas:
                clean_meta = {}
                for k, v in meta.items():
                    # Convert non-serializable types to strings
                    if isinstance(v, (list, dict)):
                        clean_meta[k] = str(v)
                    elif v is None:
                        continue  # Skip None values
                    else:
                        clean_meta[k] = str(v)
                clean_metadatas.append(clean_meta)
            
            self.collection.add(
                documents=documents,
                metadatas=clean_metadatas,
                ids=ids
            )
            
            logger.info(f"Added {len(documents)} documents to collection")
            return ids
        
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise RuntimeError(f"Could not add documents: {e}") from e
    
    def query(
        self,
        query_texts: List[str],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query the collection with optional metadata filtering.
        
        Args:
            query_texts: List of query texts
            n_results: Number of results to return
            where: Metadata filter dictionary
            where_document: Document content filter dictionary
        
        Returns:
            Dictionary with ids, documents, metadatas, and distances
        """
        if not query_texts:
            raise ValueError("Query texts cannot be empty")
        
        try:
            # Clean where clause for ChromaDB
            clean_where = None
            if where:
                clean_where = {}
                for k, v in where.items():
                    if v is not None:
                        clean_where[k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
            
            results = self.collection.query(
                query_texts=query_texts,
                n_results=min(n_results, settings.MAX_RETRIEVAL_RESULTS),
                where=clean_where,
                where_document=where_document
            )
            
            logger.debug(f"Query returned {len(results.get('ids', [])[0] if results.get('ids') else [])} results")
            return results
        
        except Exception as e:
            logger.error(f"Failed to query collection: {e}")
            raise RuntimeError(f"Could not query collection: {e}") from e
    
    def query_with_embeddings(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query using pre-computed embeddings.
        
        Args:
            query_embeddings: List of embedding vectors
            n_results: Number of results to return
            where: Metadata filter dictionary
        
        Returns:
            Dictionary with ids, documents, metadatas, and distances
        """
        try:
            clean_where = None
            if where:
                clean_where = {}
                for k, v in where.items():
                    if v is not None:
                        clean_where[k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
            
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=min(n_results, settings.MAX_RETRIEVAL_RESULTS),
                where=clean_where
            )
            
            return results
        
        except Exception as e:
            logger.error(f"Failed to query with embeddings: {e}")
            raise RuntimeError(f"Could not query with embeddings: {e}") from e
    
    def delete(self, ids: Optional[List[str]] = None, where: Optional[Dict[str, Any]] = None) -> None:
        """
        Delete documents from the collection.
        
        Args:
            ids: List of document IDs to delete
            where: Metadata filter for deletion
        """
        try:
            self.collection.delete(ids=ids, where=where)
            logger.info(f"Deleted documents (ids={ids}, where={where})")
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise RuntimeError(f"Could not delete documents: {e}") from e
    
    def update(
        self,
        ids: List[str],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Update documents in the collection.
        
        Args:
            ids: List of document IDs to update
            documents: Optional new document texts
            metadatas: Optional new metadata
        """
        try:
            clean_metadatas = None
            if metadatas:
                clean_metadatas = []
                for meta in metadatas:
                    clean_meta = {}
                    for k, v in meta.items():
                        if v is not None:
                            clean_meta[k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
                    clean_metadatas.append(clean_meta)
            
            self.collection.update(
                ids=ids,
                documents=documents,
                metadatas=clean_metadatas
            )
            
            logger.info(f"Updated {len(ids)} documents")
        
        except Exception as e:
            logger.error(f"Failed to update documents: {e}")
            raise RuntimeError(f"Could not update documents: {e}") from e
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        try:
            count = self.collection.count()
            return {
                "name": self.collection_name,
                "count": count,
                "path": settings.CHROMA_DB_PATH
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {"error": str(e)}
    
    def reset_collection(self) -> None:
        """Reset the collection (delete all documents)."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self._get_or_create_collection()
            logger.warning(f"Collection {self.collection_name} has been reset")
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            raise RuntimeError(f"Could not reset collection: {e}") from e

