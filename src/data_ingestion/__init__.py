"""
Data ingestion module for LinkedIn Thought Leadership RAG System.

This module handles the ingestion and processing of various document types
including LinkedIn posts, resumes, articles, presentations, and more.
"""

from .document_loader import DocumentLoader
from .text_processor import TextProcessor
from .ingest_documents import ingest_documents, process_document

__all__ = [
    "DocumentLoader",
    "TextProcessor", 
    "ingest_documents",
    "process_document",
] 