"""
Advanced retriever for LinkedIn Thought Leadership RAG System.

This module implements sophisticated retrieval strategies including
semantic search, style matching, and contextual filtering.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from .vector_store import VectorStore
from .embeddings import EmbeddingModel
from ..core.config import get_settings
from ..core.models import RetrievedContent, StyleExample, DocumentType
from ..core.exceptions import RetrievalError, NoRelevantContentError

logger = logging.getLogger(__name__)


class AdvancedRetriever:
    """Advanced retriever with multiple retrieval strategies."""
    
    def __init__(self):
        self.settings = get_settings()
        self.vector_store = VectorStore()
        self.embedding_model = EmbeddingModel()
        self.similarity_threshold = self.settings.similarity_threshold
        self.top_k = self.settings.top_k_retrieval
        self.max_style_examples = self.settings.max_style_examples
    
    def retrieve_relevant_content(
        self, 
        query: str, 
        target_audience: Optional[str] = None,
        content_type: Optional[str] = None
    ) -> List[RetrievedContent]:
        """
        Retrieve relevant content using multiple strategies.
        
        Args:
            query: User query
            target_audience: Target audience for filtering
            content_type: Type of content to focus on
            
        Returns:
            List of retrieved content with relevance scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode_text(query)
            
            # Build metadata filter
            filter_metadata = self._build_metadata_filter(target_audience, content_type)
            
            # Perform semantic search
            search_results = self.vector_store.search(
                query_embedding, 
                n_results=self.top_k * 2,  # Get more results for filtering
                filter_metadata=filter_metadata
            )
            
            # Filter and rank results
            relevant_content = self._filter_and_rank_results(search_results, query)
            
            if not relevant_content:
                raise NoRelevantContentError(query, self.similarity_threshold)
            
            logger.info(f"Retrieved {len(relevant_content)} relevant content items")
            return relevant_content
            
        except Exception as e:
            raise RetrievalError(
                f"Error retrieving content for query '{query}': {str(e)}",
                {"query": query, "error": str(e)}
            )
    
    def retrieve_style_examples(
        self, 
        target_audience: Optional[str] = None,
        content_type: Optional[str] = None
    ) -> List[StyleExample]:
        """
        Retrieve style examples from past LinkedIn posts.
        
        Args:
            target_audience: Target audience for style matching
            content_type: Type of content for style matching
            
        Returns:
            List of style examples with engagement metrics
        """
        try:
            # Build filter for LinkedIn posts
            filter_metadata = {
                "document_type": DocumentType.LINKEDIN_POST.value
            }
            
            if target_audience:
                filter_metadata["target_audience"] = target_audience
            if content_type:
                filter_metadata["content_type"] = content_type
            
            # Get LinkedIn posts
            posts = self.vector_store.get_documents_by_metadata(filter_metadata)
            
            # Convert to style examples
            style_examples = []
            for post in posts[:self.max_style_examples]:
                metadata = post['metadata']
                engagement_metrics = metadata.get('engagement_metrics', {})
                
                style_example = StyleExample(
                    post_text=post['document'],
                    engagement_score=self._calculate_engagement_score(engagement_metrics),
                    hashtags=metadata.get('hashtags', []),
                    post_date=metadata.get('created_at'),
                    style_characteristics=self._analyze_style_characteristics(post['document'])
                )
                style_examples.append(style_example)
            
            # Sort by engagement score
            style_examples.sort(key=lambda x: x.engagement_score, reverse=True)
            
            logger.info(f"Retrieved {len(style_examples)} style examples")
            return style_examples
            
        except Exception as e:
            raise RetrievalError(
                f"Error retrieving style examples: {str(e)}",
                {"target_audience": target_audience, "error": str(e)}
            )
    
    def retrieve_personal_context(
        self, 
        query: str,
        include_projects: bool = True,
        include_skills: bool = True
    ) -> Dict[str, Any]:
        """
        Retrieve personal context from resume/CV and portfolio.
        
        Args:
            query: User query for context relevance
            include_projects: Whether to include project information
            include_skills: Whether to include skills information
            
        Returns:
            Dictionary with personal context information
        """
        try:
            context = {
                "experience": [],
                "skills": [],
                "projects": [],
                "achievements": []
            }
            
            # Get resume/CV content
            resume_filter = {"document_type": DocumentType.RESUME_CV.value}
            resume_docs = self.vector_store.get_documents_by_metadata(resume_filter)
            
            for doc in resume_docs:
                content = doc['document']
                # Extract relevant information based on query
                if "experience" in query.lower() or "career" in query.lower():
                    context["experience"].extend(self._extract_experience(content))
                
                if include_skills and ("skill" in query.lower() or "technology" in query.lower()):
                    context["skills"].extend(self._extract_skills(content))
                
                if include_projects and "project" in query.lower():
                    context["projects"].extend(self._extract_projects(content))
                
                if "achievement" in query.lower() or "certification" in query.lower():
                    context["achievements"].extend(self._extract_achievements(content))
            
            # Get portfolio content
            portfolio_filter = {"document_type": DocumentType.PORTFOLIO.value}
            portfolio_docs = self.vector_store.get_documents_by_metadata(portfolio_filter)
            
            for doc in portfolio_docs:
                content = doc['document']
                context["projects"].extend(self._extract_projects(content))
            
            # Remove duplicates
            for key in context:
                context[key] = list(set(context[key]))
            
            logger.info(f"Retrieved personal context with {sum(len(v) for v in context.values())} items")
            return context
            
        except Exception as e:
            raise RetrievalError(
                f"Error retrieving personal context: {str(e)}",
                {"query": query, "error": str(e)}
            )
    
    def _build_metadata_filter(
        self, 
        target_audience: Optional[str], 
        content_type: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """Build metadata filter for search."""
        filter_metadata = {}
        
        if target_audience:
            filter_metadata["target_audience"] = target_audience
        
        if content_type:
            filter_metadata["content_type"] = content_type
        
        return filter_metadata if filter_metadata else None
    
    def _filter_and_rank_results(
        self, 
        search_results: List[Dict[str, Any]], 
        query: str
    ) -> List[RetrievedContent]:
        """Filter and rank search results by relevance."""
        relevant_content = []
        
        for result in search_results:
            similarity = 1 - result['distance']
            
            if similarity >= self.similarity_threshold:
                # Calculate additional relevance factors
                relevance_score = self._calculate_relevance_score(
                    result['document'], 
                    result['metadata'], 
                    query, 
                    similarity
                )
                
                retrieved_content = RetrievedContent(
                    content=result['document'],
                    source_document=result['metadata'].get('document_title', 'Unknown'),
                    document_type=DocumentType(result['metadata'].get('document_type', 'article_blog')),
                    relevance_score=relevance_score,
                    metadata=result['metadata'],
                    chunk_id=result['id']
                )
                
                relevant_content.append(retrieved_content)
        
        # Sort by relevance score
        relevant_content.sort(key=lambda x: x.relevance_score, reverse=True)
        
        # Return top results
        return relevant_content[:self.top_k]
    
    def _calculate_relevance_score(
        self, 
        content: str, 
        metadata: Dict[str, Any], 
        query: str, 
        similarity: float
    ) -> float:
        """Calculate comprehensive relevance score."""
        score = similarity
        
        # Boost score for LinkedIn posts (style examples)
        if metadata.get('document_type') == DocumentType.LINKEDIN_POST.value:
            score *= 1.2
        
        # Boost score for high engagement posts
        engagement_metrics = metadata.get('engagement_metrics', {})
        if engagement_metrics:
            engagement_score = self._calculate_engagement_score(engagement_metrics)
            score *= (1 + engagement_score * 0.1)
        
        # Boost score for recent content
        if metadata.get('created_at'):
            # Simple recency boost (would be more sophisticated in production)
            score *= 1.1
        
        # Boost score for content with relevant tags
        tags = metadata.get('tags', [])
        query_words = query.lower().split()
        tag_matches = sum(1 for tag in tags if any(word in tag.lower() for word in query_words))
        if tag_matches > 0:
            score *= (1 + tag_matches * 0.05)
        
        return min(score, 1.0)  # Cap at 1.0
    
    def _calculate_engagement_score(self, engagement_metrics: Dict[str, Any]) -> float:
        """Calculate engagement score from metrics."""
        likes = engagement_metrics.get('likes', 0)
        comments = engagement_metrics.get('comments', 0)
        shares = engagement_metrics.get('shares', 0)
        
        # Weighted engagement score
        score = (likes * 0.5 + comments * 2.0 + shares * 3.0) / 100.0
        return min(score, 1.0)  # Cap at 1.0
    
    def _analyze_style_characteristics(self, text: str) -> Dict[str, Any]:
        """Analyze writing style characteristics."""
        characteristics = {}
        
        # Sentence length
        sentences = text.split('.')
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
        characteristics['avg_sentence_length'] = avg_sentence_length
        
        # Hashtag usage
        hashtags = [word for word in text.split() if word.startswith('#')]
        characteristics['hashtag_count'] = len(hashtags)
        
        # Emoji usage
        emoji_count = sum(1 for char in text if ord(char) > 127)
        characteristics['emoji_count'] = emoji_count
        
        # Question usage
        question_count = text.count('?')
        characteristics['question_count'] = question_count
        
        # Exclamation usage
        exclamation_count = text.count('!')
        characteristics['exclamation_count'] = exclamation_count
        
        return characteristics
    
    def _extract_experience(self, content: str) -> List[str]:
        """Extract experience information from content."""
        # Simple extraction - would be more sophisticated in production
        lines = content.split('\n')
        experience = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ['experience', 'worked', 'led', 'managed']):
                experience.append(line.strip())
        
        return experience
    
    def _extract_skills(self, content: str) -> List[str]:
        """Extract skills from content."""
        # Simple extraction - would be more sophisticated in production
        skills = []
        
        # Look for common skill patterns
        skill_keywords = ['python', 'javascript', 'aws', 'docker', 'kubernetes', 'react', 'node.js']
        content_lower = content.lower()
        
        for skill in skill_keywords:
            if skill in content_lower:
                skills.append(skill.title())
        
        return skills
    
    def _extract_projects(self, content: str) -> List[str]:
        """Extract project information from content."""
        # Simple extraction - would be more sophisticated in production
        lines = content.split('\n')
        projects = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ['project', 'developed', 'built', 'created']):
                projects.append(line.strip())
        
        return projects
    
    def _extract_achievements(self, content: str) -> List[str]:
        """Extract achievements from content."""
        # Simple extraction - would be more sophisticated in production
        lines = content.split('\n')
        achievements = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ['achievement', 'certification', 'award', 'completed']):
                achievements.append(line.strip())
        
        return achievements 