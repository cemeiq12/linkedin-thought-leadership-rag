"""
Text processor for LinkedIn Thought Leadership RAG System.

This module handles text preprocessing, chunking, and cleaning
of document content for optimal retrieval and generation.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from ..core.config import get_settings
from ..core.models import DocumentMetadata, DocumentType
from ..core.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)


class TextProcessor:
    """Handles text preprocessing, chunking, and cleaning."""
    
    def __init__(self):
        self.settings = get_settings()
        self.max_chunk_size = self.settings.max_chunk_size
        self.chunk_overlap = self.settings.chunk_overlap
    
    def process_document(self, content: str, metadata: DocumentMetadata) -> List[Dict[str, Any]]:
        """
        Process a document and return chunks with metadata.
        
        Args:
            content: Raw document content
            metadata: Document metadata
            
        Returns:
            List of document chunks with metadata
        """
        try:
            # Clean the content
            cleaned_content = self._clean_text(content)
            
            # Chunk the content
            chunks = self._create_chunks(cleaned_content)
            
            # Add metadata to each chunk
            processed_chunks = []
            for i, chunk in enumerate(chunks):
                chunk_metadata = self._create_chunk_metadata(metadata, i, len(chunks))
                processed_chunks.append({
                    "content": chunk,
                    "metadata": chunk_metadata
                })
            
            logger.info(f"Processed {len(processed_chunks)} chunks from {metadata.title}")
            return processed_chunks
            
        except Exception as e:
            raise DocumentProcessingError(
                f"Error processing document {metadata.title}: {str(e)}",
                {"document_id": metadata.id, "error": str(e)}
            )
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\.\,\!\?\:\;\-\(\)\[\]\{\}\"\']', ' ', text)
        
        # Normalize quotes
        text = re.sub(r'["""]', '"', text)
        text = re.sub(r'[''']', "'", text)
        
        # Remove excessive punctuation
        text = re.sub(r'\.{3,}', '...', text)
        text = re.sub(r'\!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)
        
        # Clean up line breaks
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _create_chunks(self, text: str) -> List[str]:
        """Create overlapping chunks from text."""
        chunks = []
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        current_chunk = ""
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed chunk size
            if len(current_chunk + paragraph) > self.max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # If paragraph itself is too long, split it
                if len(paragraph) > self.max_chunk_size:
                    sub_chunks = self._split_long_paragraph(paragraph)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = paragraph
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # Apply overlap between chunks
        if len(chunks) > 1:
            chunks = self._apply_overlap(chunks)
        
        return chunks
    
    def _split_long_paragraph(self, paragraph: str) -> List[str]:
        """Split a long paragraph into smaller chunks."""
        chunks = []
        sentences = re.split(r'[.!?]+', paragraph)
        
        current_chunk = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            if len(current_chunk + sentence) > self.max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk += ". " + sentence if current_chunk else sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Apply overlap between chunks for better context."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                # First chunk: add overlap from next chunk
                if len(chunks) > 1:
                    next_chunk_start = self._get_chunk_start(chunks[1], self.chunk_overlap)
                    overlapped_chunk = chunk + "\n\n" + next_chunk_start
                else:
                    overlapped_chunk = chunk
            elif i == len(chunks) - 1:
                # Last chunk: add overlap from previous chunk
                prev_chunk_end = self._get_chunk_end(chunks[i-1], self.chunk_overlap)
                overlapped_chunk = prev_chunk_end + "\n\n" + chunk
            else:
                # Middle chunk: add overlap from both sides
                prev_chunk_end = self._get_chunk_end(chunks[i-1], self.chunk_overlap)
                next_chunk_start = self._get_chunk_start(chunks[i+1], self.chunk_overlap)
                overlapped_chunk = prev_chunk_end + "\n\n" + chunk + "\n\n" + next_chunk_start
            
            overlapped_chunks.append(overlapped_chunk)
        
        return overlapped_chunks
    
    def _get_chunk_start(self, chunk: str, overlap_size: int) -> str:
        """Get the start of a chunk for overlap."""
        words = chunk.split()
        if len(words) <= overlap_size:
            return chunk
        
        overlap_words = words[:overlap_size]
        return " ".join(overlap_words)
    
    def _get_chunk_end(self, chunk: str, overlap_size: int) -> str:
        """Get the end of a chunk for overlap."""
        words = chunk.split()
        if len(words) <= overlap_size:
            return chunk
        
        overlap_words = words[-overlap_size:]
        return " ".join(overlap_words)
    
    def _create_chunk_metadata(self, document_metadata: DocumentMetadata, chunk_index: int, total_chunks: int) -> Dict[str, Any]:
        """Create metadata for a document chunk."""
        return {
            "document_id": document_metadata.id,
            "document_title": document_metadata.title,
            "document_type": document_metadata.document_type.value,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "source_path": document_metadata.source_path,
            "tags": document_metadata.tags,
            "created_at": document_metadata.created_at.isoformat(),
            "engagement_metrics": document_metadata.engagement_metrics
        }
    
    def extract_hashtags(self, text: str) -> List[str]:
        """Extract hashtags from text."""
        hashtags = re.findall(r'#\w+', text)
        return list(set(hashtags))  # Remove duplicates
    
    def extract_mentions(self, text: str) -> List[str]:
        """Extract mentions from text."""
        mentions = re.findall(r'@\w+', text)
        return list(set(mentions))  # Remove duplicates
    
    def extract_links(self, text: str) -> List[str]:
        """Extract links from text."""
        links = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
        return list(set(links))  # Remove duplicates
    
    def analyze_writing_style(self, text: str) -> Dict[str, Any]:
        """Analyze writing style characteristics."""
        analysis = {}
        
        # Sentence length analysis
        sentences = re.split(r'[.!?]+', text)
        sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
        if sentence_lengths:
            analysis['avg_sentence_length'] = sum(sentence_lengths) / len(sentence_lengths)
            analysis['max_sentence_length'] = max(sentence_lengths)
            analysis['min_sentence_length'] = min(sentence_lengths)
        
        # Word length analysis
        words = text.split()
        word_lengths = [len(word) for word in words if word.isalpha()]
        if word_lengths:
            analysis['avg_word_length'] = sum(word_lengths) / len(word_lengths)
        
        # Vocabulary analysis
        unique_words = set(word.lower() for word in words if word.isalpha())
        analysis['vocabulary_size'] = len(unique_words)
        analysis['lexical_diversity'] = len(unique_words) / len(words) if words else 0
        
        # Punctuation analysis
        analysis['exclamation_count'] = text.count('!')
        analysis['question_count'] = text.count('?')
        analysis['hashtag_count'] = len(self.extract_hashtags(text))
        analysis['mention_count'] = len(self.extract_mentions(text))
        analysis['link_count'] = len(self.extract_links(text))
        
        # Tone indicators
        positive_words = ['great', 'amazing', 'excellent', 'wonderful', 'fantastic', 'outstanding']
        negative_words = ['terrible', 'awful', 'horrible', 'disappointing', 'frustrating']
        
        text_lower = text.lower()
        analysis['positive_tone'] = sum(1 for word in positive_words if word in text_lower)
        analysis['negative_tone'] = sum(1 for word in negative_words if word in text_lower)
        
        return analysis
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> List[str]:
        """Extract key phrases from text using simple heuristics."""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'
        }
        
        # Extract phrases (2-4 word combinations)
        words = text.lower().split()
        phrases = []
        
        for i in range(len(words) - 1):
            for j in range(2, min(5, len(words) - i + 1)):
                phrase = ' '.join(words[i:i+j])
                # Filter out phrases with too many stop words
                phrase_words = phrase.split()
                if len([w for w in phrase_words if w not in stop_words]) >= len(phrase_words) * 0.5:
                    phrases.append(phrase)
        
        # Count frequency and return top phrases
        phrase_counts = {}
        for phrase in phrases:
            phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1
        
        sorted_phrases = sorted(phrase_counts.items(), key=lambda x: x[1], reverse=True)
        return [phrase for phrase, count in sorted_phrases[:max_phrases]] 