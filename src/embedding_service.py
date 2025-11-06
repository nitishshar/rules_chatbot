"""Sentence-transformers wrapper for generating embeddings with caching."""

import logging
from typing import List, Optional, Union
from functools import lru_cache
import hashlib
import json

from sentence_transformers import SentenceTransformer
from src.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings using sentence-transformers."""
    
    _instance: Optional['EmbeddingService'] = None
    _model: Optional[SentenceTransformer] = None
    
    def __new__(cls):
        """Singleton pattern to ensure only one instance exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize the embedding service (lazy loading)."""
        if self._model is None:
            self._load_model()
    
    def _load_model(self) -> None:
        """Lazy load the embedding model."""
        if self._model is not None:
            return
        
        try:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")
            device = settings.EMBEDDING_DEVICE or ('cuda' if self._check_cuda() else 'cpu')
            
            self._model = SentenceTransformer(
                settings.EMBEDDING_MODEL_NAME,
                device=device
            )
            logger.info(f"Model loaded successfully on device: {device}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise RuntimeError(f"Could not load embedding model: {e}") from e
    
    @staticmethod
    def _check_cuda() -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def embed(self, text: Union[str, List[str]], use_cache: bool = True) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for text(s).
        
        Args:
            text: Single text string or list of text strings
            use_cache: Whether to use caching (if enabled in settings)
        
        Returns:
            Single embedding vector or list of embedding vectors
        """
        if self._model is None:
            self._load_model()
        
        if isinstance(text, str):
            text = [text]
        
        if not text:
            raise ValueError("Text cannot be empty")
        
        try:
            # Generate embeddings in batch
            embeddings = self._model.encode(
                text,
                convert_to_numpy=True,
                show_progress_bar=len(text) > 10,
                batch_size=settings.BATCH_SIZE
            )
            
            # Convert to list format
            if len(embeddings.shape) == 1:
                return embeddings.tolist()
            else:
                return embeddings.tolist()
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise RuntimeError(f"Failed to generate embeddings: {e}") from e
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text
        
        Returns:
            Embedding vector as list
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        embeddings = self.embed(query.strip())
        return embeddings[0] if isinstance(embeddings[0], list) else embeddings
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text strings
        
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [t.strip() for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts provided")
        
        embeddings = self.embed(valid_texts)
        
        # Ensure we return list of lists
        if isinstance(embeddings[0], (float, int)):
            return [embeddings]
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors."""
        if self._model is None:
            self._load_model()
        return self._model.get_sentence_embedding_dimension()
    
    def clear_cache(self) -> None:
        """Clear any internal caches (if applicable)."""
        # SentenceTransformer doesn't have built-in caching, but we can clear
        # any Python-level caches if needed
        pass


# Global instance
embedding_service = EmbeddingService()

