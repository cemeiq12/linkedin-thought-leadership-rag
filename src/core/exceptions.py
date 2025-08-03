"""
Custom exceptions for LinkedIn Thought Leadership RAG System.

This module defines all custom exceptions used throughout the application
to provide meaningful error messages and proper error handling.
"""

from typing import Optional, Dict, Any


class LinkedInRAGError(Exception):
    """Base exception for LinkedIn RAG system."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ConfigurationError(LinkedInRAGError):
    """Raised when there's a configuration issue."""
    pass


class DocumentProcessingError(LinkedInRAGError):
    """Raised when there's an error processing documents."""
    pass


class RetrievalError(LinkedInRAGError):
    """Raised when there's an error during content retrieval."""
    pass


class GenerationError(LinkedInRAGError):
    """Raised when there's an error during content generation."""
    pass


class ValidationError(LinkedInRAGError):
    """Raised when input validation fails."""
    pass


class AuthenticationError(LinkedInRAGError):
    """Raised when authentication fails."""
    pass


class RateLimitError(LinkedInRAGError):
    """Raised when rate limits are exceeded."""
    pass


class VectorDBError(LinkedInRAGError):
    """Raised when there's an error with the vector database."""
    pass


class EmbeddingError(LinkedInRAGError):
    """Raised when there's an error generating embeddings."""
    pass


class StyleAnalysisError(LinkedInRAGError):
    """Raised when there's an error analyzing writing style."""
    pass


class TrendAnalysisError(LinkedInRAGError):
    """Raised when there's an error analyzing trends."""
    pass


class EngagementPredictionError(LinkedInRAGError):
    """Raised when there's an error predicting engagement."""
    pass


class FileTypeNotSupportedError(DocumentProcessingError):
    """Raised when a file type is not supported."""
    
    def __init__(self, file_extension: str, supported_types: list):
        message = f"File type '{file_extension}' is not supported. Supported types: {', '.join(supported_types)}"
        details = {
            "file_extension": file_extension,
            "supported_types": supported_types
        }
        super().__init__(message, details)


class DocumentTooLargeError(DocumentProcessingError):
    """Raised when a document is too large to process."""
    
    def __init__(self, file_size: int, max_size: int):
        message = f"Document size ({file_size} bytes) exceeds maximum allowed size ({max_size} bytes)"
        details = {
            "file_size": file_size,
            "max_size": max_size
        }
        super().__init__(message, details)


class NoRelevantContentError(RetrievalError):
    """Raised when no relevant content is found for a query."""
    
    def __init__(self, query: str, similarity_threshold: float):
        message = f"No content found for query '{query}' with similarity threshold {similarity_threshold}"
        details = {
            "query": query,
            "similarity_threshold": similarity_threshold
        }
        super().__init__(message, details)


class InsufficientStyleDataError(StyleAnalysisError):
    """Raised when there's insufficient data for style analysis."""
    
    def __init__(self, required_posts: int, available_posts: int):
        message = f"Insufficient style data. Need at least {required_posts} posts, but only {available_posts} available"
        details = {
            "required_posts": required_posts,
            "available_posts": available_posts
        }
        super().__init__(message, details)


class ContentGenerationTimeoutError(GenerationError):
    """Raised when content generation times out."""
    
    def __init__(self, timeout_seconds: int):
        message = f"Content generation timed out after {timeout_seconds} seconds"
        details = {
            "timeout_seconds": timeout_seconds
        }
        super().__init__(message, details)


class APIQuotaExceededError(LinkedInRAGError):
    """Raised when API quota is exceeded."""
    
    def __init__(self, api_name: str, quota_limit: int, current_usage: int):
        message = f"API quota exceeded for {api_name}. Limit: {quota_limit}, Usage: {current_usage}"
        details = {
            "api_name": api_name,
            "quota_limit": quota_limit,
            "current_usage": current_usage
        }
        super().__init__(message, details)


class InvalidContentRequestError(ValidationError):
    """Raised when a content request is invalid."""
    
    def __init__(self, field: str, value: Any, reason: str):
        message = f"Invalid {field}: {value}. {reason}"
        details = {
            "field": field,
            "value": value,
            "reason": reason
        }
        super().__init__(message, details)


class DatabaseConnectionError(VectorDBError):
    """Raised when there's a database connection error."""
    
    def __init__(self, database_url: str, error: str):
        message = f"Failed to connect to database at {database_url}: {error}"
        details = {
            "database_url": database_url,
            "error": error
        }
        super().__init__(message, details)


class EmbeddingModelError(EmbeddingError):
    """Raised when there's an error with the embedding model."""
    
    def __init__(self, model_name: str, error: str):
        message = f"Error with embedding model '{model_name}': {error}"
        details = {
            "model_name": model_name,
            "error": error
        }
        super().__init__(message, details)


def handle_exception(func):
    """Decorator to handle exceptions and provide consistent error responses."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except LinkedInRAGError as e:
            # Re-raise custom exceptions as-is
            raise e
        except Exception as e:
            # Wrap unexpected exceptions
            raise LinkedInRAGError(
                message=f"Unexpected error: {str(e)}",
                details={"original_error": str(e), "error_type": type(e).__name__}
            )
    return wrapper 