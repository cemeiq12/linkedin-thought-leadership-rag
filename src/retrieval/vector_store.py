"""
Vector store for LinkedIn Thought Leadership RAG System.

This module handles vector database operations using ChromaDB
for storing and retrieving document embeddings.
"""

import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from ..core.config import get_settings
from ..core.exceptions import VectorDBError, DatabaseConnectionError

logger = logging.getLogger(__name__)


class VectorStore:
    """Handles vector database operations using ChromaDB."""
    
    def __init__(self, collection_name: str = "linkedin_rag"):
        self.settings = get_settings()
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection."""
        try:
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.settings.chroma_persist_directory,
                settings=ChromaSettings(
                    anonymized_telemetry=False
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "LinkedIn RAG System Document Collection"}
            )
            
            logger.info(f"Initialized vector store: {self.collection_name}")
            
        except Exception as e:
            raise DatabaseConnectionError(
                self.settings.chroma_persist_directory,
                f"Failed to initialize vector store: {str(e)}"
            )
    
    def add_documents(
        self, 
        texts: List[str], 
        embeddings: np.ndarray, 
        metadatas: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            texts: List of document texts
            embeddings: Embedding vectors
            metadatas: List of metadata dictionaries
            
        Returns:
            List of document IDs
        """
        try:
            # Generate unique IDs for documents
            ids = [str(uuid.uuid4()) for _ in texts]
            
            # Convert embeddings to list format for ChromaDB
            embedding_list = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
            
            # Add documents to collection
            self.collection.add(
                documents=texts,
                embeddings=embedding_list,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Added {len(texts)} documents to vector store")
            return ids
            
        except Exception as e:
            raise VectorDBError(
                f"Error adding documents to vector store: {str(e)}",
                {"documents_count": len(texts), "error": str(e)}
            )
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            List of search results with documents and metadata
        """
        try:
            # Convert embedding to list format
            query_embedding_list = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
            
            # Perform search
            results = self.collection.query(
                query_embeddings=[query_embedding_list],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['documents'][0])):
                result = {
                    'document': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'id': results['ids'][0][i]
                }
                formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            raise VectorDBError(
                f"Error searching vector store: {str(e)}",
                {"query_embedding_shape": query_embedding.shape, "error": str(e)}
            )
    
    def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a document by its ID.
        
        Args:
            document_id: Document ID
            
        Returns:
            Document data or None if not found
        """
        try:
            results = self.collection.get(ids=[document_id])
            
            if results['documents']:
                return {
                    'document': results['documents'][0],
                    'metadata': results['metadatas'][0],
                    'id': results['ids'][0]
                }
            else:
                return None
                
        except Exception as e:
            raise VectorDBError(
                f"Error retrieving document {document_id}: {str(e)}"
            )
    
    def get_documents_by_metadata(self, filter_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Get documents by metadata filter.
        
        Args:
            filter_metadata: Metadata filter criteria
            
        Returns:
            List of matching documents
        """
        try:
            results = self.collection.get(where=filter_metadata)
            
            documents = []
            for i in range(len(results['documents'])):
                document = {
                    'document': results['documents'][i],
                    'metadata': results['metadatas'][i],
                    'id': results['ids'][i]
                }
                documents.append(document)
            
            return documents
            
        except Exception as e:
            raise VectorDBError(
                f"Error retrieving documents by metadata: {str(e)}"
            )
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document by its ID.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            True if deleted, False if not found
        """
        try:
            self.collection.delete(ids=[document_id])
            logger.info(f"Deleted document: {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {str(e)}")
            return False
    
    def delete_documents_by_metadata(self, filter_metadata: Dict[str, Any]) -> int:
        """
        Delete documents by metadata filter.
        
        Args:
            filter_metadata: Metadata filter criteria
            
        Returns:
            Number of documents deleted
        """
        try:
            # Get documents matching filter
            documents = self.get_documents_by_metadata(filter_metadata)
            
            if documents:
                ids = [doc['id'] for doc in documents]
                self.collection.delete(ids=ids)
                logger.info(f"Deleted {len(ids)} documents")
                return len(ids)
            else:
                return 0
                
        except Exception as e:
            raise VectorDBError(
                f"Error deleting documents by metadata: {str(e)}"
            )
    
    def get_collection_size(self) -> int:
        """Get the total number of documents in the collection."""
        try:
            return self.collection.count()
        except Exception as e:
            logger.error(f"Error getting collection size: {str(e)}")
            return 0
    
    def document_exists(self, source_path: str) -> bool:
        """
        Check if a document exists by its source path.
        
        Args:
            source_path: Source file path
            
        Returns:
            True if document exists, False otherwise
        """
        try:
            results = self.collection.get(
                where={"source_path": source_path}
            )
            return len(results['documents']) > 0
        except Exception as e:
            logger.error(f"Error checking document existence: {str(e)}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            total_documents = self.collection.count()
            
            # Get sample of documents for metadata analysis
            sample_results = self.collection.get(limit=100)
            
            # Analyze document types
            document_types = {}
            for metadata in sample_results['metadatas']:
                doc_type = metadata.get('document_type', 'unknown')
                document_types[doc_type] = document_types.get(doc_type, 0) + 1
            
            return {
                'total_documents': total_documents,
                'document_types': document_types,
                'collection_name': self.collection_name
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {'error': str(e)}
    
    def clear_collection(self) -> bool:
        """Clear all documents from the collection."""
        try:
            self.collection.delete(where={})
            logger.info("Cleared all documents from collection")
            return True
        except Exception as e:
            logger.error(f"Error clearing collection: {str(e)}")
            return False
    
    def update_document_metadata(self, document_id: str, new_metadata: Dict[str, Any]) -> bool:
        """
        Update metadata for a document.
        
        Args:
            document_id: Document ID
            new_metadata: New metadata to set
            
        Returns:
            True if updated, False if not found
        """
        try:
            # Get current document
            current_doc = self.get_document_by_id(document_id)
            if not current_doc:
                return False
            
            # Update metadata
            self.collection.update(
                ids=[document_id],
                metadatas=[new_metadata]
            )
            
            logger.info(f"Updated metadata for document: {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating document metadata: {str(e)}")
            return False 