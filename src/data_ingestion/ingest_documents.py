"""
Main document ingestion script for LinkedIn Thought Leadership RAG System.

This module orchestrates the entire document ingestion process including
loading, processing, and storing documents in the vector database.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm

from .document_loader import DocumentLoader
from .text_processor import TextProcessor
from ..retrieval.vector_store import VectorStore
from ..retrieval.embeddings import EmbeddingModel
from ..core.config import get_settings
from ..core.exceptions import DocumentProcessingError, VectorDBError

logger = logging.getLogger(__name__)


def ingest_documents(
    documents_path: Optional[str] = None,
    batch_size: Optional[int] = None,
    force_reprocess: bool = False
) -> Dict[str, Any]:
    """
    Ingest documents from the specified path into the vector database.
    
    Args:
        documents_path: Path to documents directory (defaults to settings)
        batch_size: Number of documents to process in each batch
        force_reprocess: Whether to reprocess already ingested documents
        
    Returns:
        Dictionary with ingestion statistics
    """
    settings = get_settings()
    documents_path = Path(documents_path or settings.raw_documents_path)
    batch_size = batch_size or settings.batch_size
    
    if not documents_path.exists():
        raise FileNotFoundError(f"Documents path does not exist: {documents_path}")
    
    # Initialize components
    document_loader = DocumentLoader()
    text_processor = TextProcessor()
    embedding_model = EmbeddingModel()
    vector_store = VectorStore()
    
    # Get list of documents to process
    document_files = _get_document_files(documents_path, settings.supported_file_types)
    
    if not document_files:
        logger.warning(f"No supported documents found in {documents_path}")
        return {"status": "no_documents", "processed": 0, "errors": 0}
    
    logger.info(f"Found {len(document_files)} documents to process")
    
    # Process documents in batches
    processed_count = 0
    error_count = 0
    errors = []
    
    for i in tqdm(range(0, len(document_files), batch_size), desc="Processing documents"):
        batch_files = document_files[i:i + batch_size]
        batch_results = _process_document_batch(
            batch_files, document_loader, text_processor, embedding_model, vector_store, force_reprocess
        )
        
        processed_count += batch_results["processed"]
        error_count += batch_results["errors"]
        errors.extend(batch_results["error_details"])
    
    # Summary
    summary = {
        "status": "completed",
        "total_documents": len(document_files),
        "processed": processed_count,
        "errors": error_count,
        "error_details": errors,
        "vector_db_size": vector_store.get_collection_size()
    }
    
    logger.info(f"Ingestion completed: {processed_count} processed, {error_count} errors")
    return summary


def process_document(
    file_path: str,
    document_loader: Optional[DocumentLoader] = None,
    text_processor: Optional[TextProcessor] = None,
    embedding_model: Optional[EmbeddingModel] = None,
    vector_store: Optional[VectorStore] = None
) -> Dict[str, Any]:
    """
    Process a single document and add it to the vector database.
    
    Args:
        file_path: Path to the document file
        document_loader: Optional DocumentLoader instance
        text_processor: Optional TextProcessor instance
        embedding_model: Optional EmbeddingModel instance
        vector_store: Optional VectorStore instance
        
    Returns:
        Dictionary with processing results
    """
    # Initialize components if not provided
    if document_loader is None:
        document_loader = DocumentLoader()
    if text_processor is None:
        text_processor = TextProcessor()
    if embedding_model is None:
        embedding_model = EmbeddingModel()
    if vector_store is None:
        vector_store = VectorStore()
    
    start_time = time.time()
    
    try:
        # Load document
        logger.info(f"Loading document: {file_path}")
        document_data = document_loader.load_document(file_path)
        content = document_data["content"]
        metadata = document_data["metadata"]
        
        # Process document into chunks
        logger.info(f"Processing document: {metadata.title}")
        chunks = text_processor.process_document(content, metadata)
        
        # Generate embeddings for chunks
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        chunk_texts = [chunk["content"] for chunk in chunks]
        chunk_metadatas = [chunk["metadata"] for chunk in chunks]
        
        embeddings = embedding_model.encode_batch(chunk_texts)
        
        # Store in vector database
        logger.info("Storing chunks in vector database")
        vector_store.add_documents(chunk_texts, embeddings, chunk_metadatas)
        
        processing_time = time.time() - start_time
        
        return {
            "status": "success",
            "document_id": metadata.id,
            "title": metadata.title,
            "chunks_processed": len(chunks),
            "processing_time": processing_time,
            "file_size": metadata.file_size,
            "word_count": metadata.word_count
        }
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Error processing {file_path}: {str(e)}")
        
        return {
            "status": "error",
            "file_path": file_path,
            "error": str(e),
            "processing_time": processing_time
        }


def _get_document_files(documents_path: Path, supported_types: List[str]) -> List[Path]:
    """Get list of supported document files from the directory."""
    document_files = []
    
    for file_path in documents_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in supported_types:
            document_files.append(file_path)
    
    return sorted(document_files)


def _process_document_batch(
    batch_files: List[Path],
    document_loader: DocumentLoader,
    text_processor: TextProcessor,
    embedding_model: EmbeddingModel,
    vector_store: VectorStore,
    force_reprocess: bool
) -> Dict[str, Any]:
    """Process a batch of documents."""
    processed_count = 0
    error_count = 0
    error_details = []
    
    for file_path in batch_files:
        try:
            # Check if document already exists in vector store
            if not force_reprocess and vector_store.document_exists(str(file_path)):
                logger.debug(f"Document already exists, skipping: {file_path}")
                continue
            
            result = process_document(
                str(file_path), document_loader, text_processor, embedding_model, vector_store
            )
            
            if result["status"] == "success":
                processed_count += 1
                logger.info(f"Successfully processed: {result['title']}")
            else:
                error_count += 1
                error_details.append(result)
                
        except Exception as e:
            error_count += 1
            error_details.append({
                "file_path": str(file_path),
                "error": str(e)
            })
            logger.error(f"Error processing {file_path}: {str(e)}")
    
    return {
        "processed": processed_count,
        "errors": error_count,
        "error_details": error_details
    }


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest documents into LinkedIn RAG system")
    parser.add_argument("--path", help="Path to documents directory")
    parser.add_argument("--batch-size", type=int, help="Batch size for processing")
    parser.add_argument("--force", action="store_true", help="Force reprocess existing documents")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        results = ingest_documents(
            documents_path=args.path,
            batch_size=args.batch_size,
            force_reprocess=args.force
        )
        
        print(f"\nIngestion Results:")
        print(f"Status: {results['status']}")
        print(f"Total documents: {results['total_documents']}")
        print(f"Processed: {results['processed']}")
        print(f"Errors: {results['errors']}")
        print(f"Vector DB size: {results['vector_db_size']}")
        
        if results['error_details']:
            print(f"\nErrors:")
            for error in results['error_details']:
                print(f"  - {error}")
                
    except Exception as e:
        logger.error(f"Ingestion failed: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 