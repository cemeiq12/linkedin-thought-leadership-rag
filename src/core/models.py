"""
Pydantic models for LinkedIn Thought Leadership RAG System.

This module defines all the data models used throughout the application
including content requests, responses, document metadata, and enums.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator


class TargetAudience(str, Enum):
    """Target audience types for LinkedIn posts."""
    RECRUITERS = "recruiters"
    COLLEAGUES = "colleagues"
    STUDENTS = "students"
    INDUSTRY_PEERS = "industry_peers"
    PROFESSIONAL_NETWORK = "professional_network"
    GENERAL = "general"


class ContentType(str, Enum):
    """Types of LinkedIn content."""
    THOUGHT_LEADERSHIP = "thought_leadership"
    ANNOUNCEMENT = "announcement"
    CELEBRATION = "celebration"
    INSIGHT = "insight"
    QUESTION = "question"
    STORY = "story"
    TIP = "tip"
    NEWS_COMMENTARY = "news_commentary"


class PostStyle(str, Enum):
    """Writing style preferences."""
    PROFESSIONAL = "professional"
    CONVERSATIONAL = "conversational"
    AUTHORITATIVE = "authoritative"
    INSPIRATIONAL = "inspirational"
    ANALYTICAL = "analytical"
    STORYTELLING = "storytelling"


class DocumentType(str, Enum):
    """Types of documents that can be ingested."""
    LINKEDIN_POST = "linkedin_post"
    RESUME_CV = "resume_cv"
    PORTFOLIO = "portfolio"
    ARTICLE_BLOG = "article_blog"
    PRESENTATION = "presentation"
    MEETING_NOTES = "meeting_notes"
    INDUSTRY_RESEARCH = "industry_research"
    CERTIFICATION = "certification"
    PROJECT_DOCUMENTATION = "project_documentation"


class DocumentMetadata(BaseModel):
    """Metadata for ingested documents."""
    id: str = Field(..., description="Unique document identifier")
    title: str = Field(..., description="Document title")
    document_type: DocumentType = Field(..., description="Type of document")
    source_path: str = Field(..., description="Path to the original document")
    file_extension: str = Field(..., description="File extension")
    file_size: int = Field(..., description="File size in bytes")
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    author: Optional[str] = Field(None, description="Document author")
    tags: List[str] = Field(default_factory=list, description="Document tags")
    summary: Optional[str] = Field(None, description="Document summary")
    word_count: Optional[int] = Field(None, description="Word count")
    engagement_metrics: Optional[Dict[str, Any]] = Field(
        None, description="Engagement metrics for LinkedIn posts"
    )
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RetrievedContent(BaseModel):
    """Content retrieved from the knowledge base."""
    content: str = Field(..., description="Retrieved content text")
    source_document: str = Field(..., description="Source document ID")
    document_type: DocumentType = Field(..., description="Type of source document")
    relevance_score: float = Field(..., description="Relevance score (0-1)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    chunk_id: Optional[str] = Field(None, description="Chunk identifier")


class StyleExample(BaseModel):
    """Example of writing style from past posts."""
    post_text: str = Field(..., description="Example post text")
    engagement_score: float = Field(..., description="Engagement score")
    hashtags: List[str] = Field(default_factory=list, description="Used hashtags")
    post_date: datetime = Field(..., description="Post date")
    style_characteristics: Dict[str, Any] = Field(
        default_factory=dict, description="Style characteristics"
    )


class ContentRequest(BaseModel):
    """Request for content generation."""
    query: str = Field(..., description="User's content request or goal")
    target_audience: TargetAudience = Field(
        default=TargetAudience.PROFESSIONAL_NETWORK,
        description="Target audience for the post"
    )
    content_type: ContentType = Field(
        default=ContentType.THOUGHT_LEADERSHIP,
        description="Type of content to generate"
    )
    post_style: Optional[PostStyle] = Field(
        None, description="Preferred writing style"
    )
    max_length: Optional[int] = Field(
        None, description="Maximum post length in characters"
    )
    include_hashtags: bool = Field(
        default=True, description="Whether to include hashtag suggestions"
    )
    include_call_to_action: bool = Field(
        default=True, description="Whether to include call to action"
    )
    specific_topics: List[str] = Field(
        default_factory=list, description="Specific topics to focus on"
    )
    exclude_topics: List[str] = Field(
        default_factory=list, description="Topics to avoid"
    )
    personal_context: Optional[str] = Field(
        None, description="Additional personal context"
    )
    generate_variations: int = Field(
        default=1, description="Number of variations to generate"
    )
    
    @validator('max_length')
    def validate_max_length(cls, v):
        if v is not None and (v < 100 or v > 3000):
            raise ValueError('max_length must be between 100 and 3000 characters')
        return v
    
    @validator('generate_variations')
    def validate_variations(cls, v):
        if v < 1 or v > 5:
            raise ValueError('generate_variations must be between 1 and 5')
        return v


class GeneratedPost(BaseModel):
    """Generated LinkedIn post content."""
    content: str = Field(..., description="Generated post content")
    hashtags: List[str] = Field(default_factory=list, description="Suggested hashtags")
    call_to_action: Optional[str] = Field(None, description="Call to action")
    estimated_engagement: Optional[float] = Field(
        None, description="Estimated engagement score"
    )
    style_analysis: Optional[Dict[str, Any]] = Field(
        None, description="Style analysis results"
    )
    sources_used: List[str] = Field(
        default_factory=list, description="Source documents used"
    )
    generation_metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Generation metadata"
    )


class ContentResponse(BaseModel):
    """Response containing generated content."""
    request_id: str = Field(..., description="Unique request identifier")
    generated_posts: List[GeneratedPost] = Field(..., description="Generated posts")
    retrieval_summary: Dict[str, Any] = Field(
        default_factory=dict, description="Retrieval process summary"
    )
    style_analysis: Optional[Dict[str, Any]] = Field(
        None, description="Overall style analysis"
    )
    recommendations: List[str] = Field(
        default_factory=list, description="Additional recommendations"
    )
    processing_time: float = Field(..., description="Processing time in seconds")
    created_at: datetime = Field(default_factory=datetime.now)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class TrendData(BaseModel):
    """Current trend information."""
    topic: str = Field(..., description="Trending topic")
    relevance_score: float = Field(..., description="Relevance to user's domain")
    hashtags: List[str] = Field(default_factory=list, description="Related hashtags")
    description: str = Field(..., description="Trend description")
    source: str = Field(..., description="Trend source")


class EngagementPrediction(BaseModel):
    """Prediction for post engagement."""
    estimated_likes: int = Field(..., description="Estimated number of likes")
    estimated_comments: int = Field(..., description="Estimated number of comments")
    estimated_shares: int = Field(..., description="Estimated number of shares")
    confidence_score: float = Field(..., description="Prediction confidence (0-1)")
    factors: List[str] = Field(default_factory=list, description="Factors influencing prediction")


class SystemHealth(BaseModel):
    """System health and status information."""
    status: str = Field(..., description="System status")
    documents_ingested: int = Field(..., description="Number of ingested documents")
    vector_db_size: int = Field(..., description="Vector database size")
    last_ingestion: Optional[datetime] = Field(None, description="Last document ingestion")
    api_requests_processed: int = Field(..., description="Total API requests processed")
    average_response_time: float = Field(..., description="Average response time")
    error_rate: float = Field(..., description="Error rate percentage")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        } 