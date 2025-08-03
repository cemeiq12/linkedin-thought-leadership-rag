"""
Embedding model for LinkedIn Thought Leadership RAG System.

This module handles text embedding generation using sentence transformers
for semantic search and retrieval.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from sentence_transformers import SentenceTransformer
from ..core.config import get_settings
from ..core.exceptions import EmbeddingModelError

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Handles text embedding generation using sentence transformers."""
    
    def __init__(self, model_name: Optional[str] = None):
        self.settings = get_settings()
        self.model_name = model_name or self.settings.embedding_model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Successfully loaded embedding model: {self.model_name}")
        except Exception as e:
            raise EmbeddingModelError(
                self.model_name, 
                f"Failed to load model: {str(e)}"
            )
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode a single text into embeddings.
        
        Args:
            text: Input text to encode
            
        Returns:
            Embedding vector as numpy array
        """
        try:
            embedding = self.model.encode(text)
            return embedding
        except Exception as e:
            raise EmbeddingModelError(
                self.model_name,
                f"Error encoding text: {str(e)}"
            )
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode a batch of texts into embeddings.
        
        Args:
            texts: List of texts to encode
            
        Returns:
            Embedding vectors as numpy array
        """
        try:
            embeddings = self.model.encode(texts)
            return embeddings
        except Exception as e:
            raise EmbeddingModelError(
                self.model_name,
                f"Error encoding batch: {str(e)}"
            )
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors."""
        if self.model is None:
            raise EmbeddingModelError(
                self.model_name,
                "Model not loaded"
            )
        return self.model.get_sentence_embedding_dimension()
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        try:
            # Normalize embeddings
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            # Compute cosine similarity
            similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            raise EmbeddingModelError(
                self.model_name,
                f"Error computing similarity: {str(e)}"
            )
    
    def find_most_similar(self, query_embedding: np.ndarray, candidate_embeddings: List[np.ndarray]) -> tuple:
        """
        Find the most similar embedding from a list of candidates.
        
        Args:
            query_embedding: Query embedding
            candidate_embeddings: List of candidate embeddings
            
        Returns:
            Tuple of (index, similarity_score)
        """
        similarities = []
        for candidate in candidate_embeddings:
            similarity = self.compute_similarity(query_embedding, candidate)
            similarities.append(similarity)
        
        max_index = np.argmax(similarities)
        max_similarity = similarities[max_index]
        
        return max_index, max_similarity
    
    def encode_with_metadata(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Encode text and include metadata in the result.
        
        Args:
            text: Text to encode
            metadata: Additional metadata
            
        Returns:
            Dictionary with embedding and metadata
        """
        embedding = self.encode_text(text)
        return {
            "embedding": embedding,
            "text": text,
            "metadata": metadata
        }
    
    def batch_encode_with_metadata(self, texts_with_metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Encode a batch of texts with metadata.
        
        Args:
            texts_with_metadata: List of dicts with 'text' and 'metadata' keys
            
        Returns:
            List of dicts with embeddings and metadata
        """
        texts = [item["text"] for item in texts_with_metadata]
        embeddings = self.encode_batch(texts)
        
        results = []
        for i, (embedding, item) in enumerate(zip(embeddings, texts_with_metadata)):
            results.append({
                "embedding": embedding,
                "text": item["text"],
                "metadata": item["metadata"]
            })
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {"error": "Model not loaded"}
        
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.get_embedding_dimension(),
            "max_seq_length": getattr(self.model, 'max_seq_length', 'Unknown'),
            "device": str(self.model.device)
        } 