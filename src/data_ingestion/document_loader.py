"""
Document loader for LinkedIn Thought Leadership RAG System.

This module handles loading and parsing of various document formats
including PDF, DOCX, TXT, JSON, CSV, and more.
"""

import json
import csv
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import uuid

import pandas as pd
from pypdf import PdfReader
from docx import Document as DocxDocument
from openpyxl import load_workbook

from ..core.config import get_settings
from ..core.models import DocumentMetadata, DocumentType
from ..core.exceptions import (
    FileTypeNotSupportedError,
    DocumentTooLargeError,
    DocumentProcessingError,
)

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading and parsing of various document formats."""
    
    def __init__(self):
        self.settings = get_settings()
        self.supported_types = self.settings.supported_file_types
        self.max_file_size = 50 * 1024 * 1024  # 50MB limit
    
    def load_document(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load and parse a document from file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document content and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        # Validate file type
        if file_path.suffix.lower() not in self.supported_types:
            raise FileTypeNotSupportedError(
                file_path.suffix.lower(), 
                self.supported_types
            )
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self.max_file_size:
            raise DocumentTooLargeError(file_size, self.max_file_size)
        
        # Determine document type
        document_type = self._infer_document_type(file_path)
        
        # Load content based on file type
        content = self._load_content(file_path)
        
        # Create metadata
        metadata = self._create_metadata(file_path, document_type, content)
        
        return {
            "content": content,
            "metadata": metadata
        }
    
    def _infer_document_type(self, file_path: Path) -> DocumentType:
        """Infer document type based on file name and content."""
        file_name = file_path.name.lower()
        
        # LinkedIn posts (JSON format with specific structure)
        if file_name.startswith("linkedin_") or "posts" in file_name:
            return DocumentType.LINKEDIN_POST
        
        # Resume/CV files
        if any(keyword in file_name for keyword in ["resume", "cv", "curriculum"]):
            return DocumentType.RESUME_CV
        
        # Portfolio files
        if any(keyword in file_name for keyword in ["portfolio", "projects", "work"]):
            return DocumentType.PORTFOLIO
        
        # Articles and blogs
        if any(keyword in file_name for keyword in ["article", "blog", "post", "writing"]):
            return DocumentType.ARTICLE_BLOG
        
        # Presentations
        if any(keyword in file_name for keyword in ["presentation", "slides", "deck"]):
            return DocumentType.PRESENTATION
        
        # Meeting notes
        if any(keyword in file_name for keyword in ["meeting", "notes", "minutes"]):
            return DocumentType.MEETING_NOTES
        
        # Industry research
        if any(keyword in file_name for keyword in ["research", "industry", "analysis"]):
            return DocumentType.INDUSTRY_RESEARCH
        
        # Certifications
        if any(keyword in file_name for keyword in ["certification", "cert", "license"]):
            return DocumentType.CERTIFICATION
        
        # Project documentation
        if any(keyword in file_name for keyword in ["project", "documentation", "docs"]):
            return DocumentType.PROJECT_DOCUMENTATION
        
        # Default to article/blog for text-based files
        return DocumentType.ARTICLE_BLOG
    
    def _load_content(self, file_path: Path) -> str:
        """Load content from file based on its type."""
        file_extension = file_path.suffix.lower()
        
        try:
            if file_extension == ".pdf":
                return self._load_pdf(file_path)
            elif file_extension == ".docx":
                return self._load_docx(file_path)
            elif file_extension == ".txt":
                return self._load_txt(file_path)
            elif file_extension == ".md":
                return self._load_markdown(file_path)
            elif file_extension == ".json":
                return self._load_json(file_path)
            elif file_extension == ".csv":
                return self._load_csv(file_path)
            elif file_extension in [".xlsx", ".xls"]:
                return self._load_excel(file_path)
            elif file_extension == ".html":
                return self._load_html(file_path)
            elif file_extension == ".xml":
                return self._load_xml(file_path)
            else:
                # Fallback to text loading
                return self._load_txt(file_path)
                
        except Exception as e:
            raise DocumentProcessingError(
                f"Error loading {file_path}: {str(e)}",
                {"file_path": str(file_path), "error": str(e)}
            )
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load content from PDF file."""
        try:
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            raise DocumentProcessingError(f"Error reading PDF {file_path}: {str(e)}")
    
    def _load_docx(self, file_path: Path) -> str:
        """Load content from DOCX file."""
        try:
            doc = DocxDocument(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            raise DocumentProcessingError(f"Error reading DOCX {file_path}: {str(e)}")
    
    def _load_txt(self, file_path: Path) -> str:
        """Load content from text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read().strip()
    
    def _load_markdown(self, file_path: Path) -> str:
        """Load content from markdown file."""
        return self._load_txt(file_path)
    
    def _load_json(self, file_path: Path) -> str:
        """Load content from JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle LinkedIn posts JSON structure
            if isinstance(data, list) and len(data) > 0:
                if "content" in data[0]:
                    # LinkedIn posts format
                    posts = []
                    for post in data:
                        if isinstance(post, dict) and "content" in post:
                            posts.append(post["content"])
                    return "\n\n".join(posts)
                else:
                    # Generic list format
                    return json.dumps(data, indent=2)
            elif isinstance(data, dict):
                # Convert dict to readable text
                return self._dict_to_text(data)
            else:
                return json.dumps(data, indent=2)
                
        except Exception as e:
            raise DocumentProcessingError(f"Error reading JSON {file_path}: {str(e)}")
    
    def _load_csv(self, file_path: Path) -> str:
        """Load content from CSV file."""
        try:
            df = pd.read_csv(file_path)
            return df.to_string(index=False)
        except Exception as e:
            raise DocumentProcessingError(f"Error reading CSV {file_path}: {str(e)}")
    
    def _load_excel(self, file_path: Path) -> str:
        """Load content from Excel file."""
        try:
            df = pd.read_excel(file_path)
            return df.to_string(index=False)
        except Exception as e:
            raise DocumentProcessingError(f"Error reading Excel {file_path}: {str(e)}")
    
    def _load_html(self, file_path: Path) -> str:
        """Load content from HTML file."""
        try:
            from bs4 import BeautifulSoup
            with open(file_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
                return soup.get_text()
        except ImportError:
            # Fallback to basic text extraction
            return self._load_txt(file_path)
    
    def _load_xml(self, file_path: Path) -> str:
        """Load content from XML file."""
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(file_path)
            root = tree.getroot()
            return ET.tostring(root, encoding='unicode')
        except Exception as e:
            raise DocumentProcessingError(f"Error reading XML {file_path}: {str(e)}")
    
    def _dict_to_text(self, data: Dict[str, Any], indent: int = 0) -> str:
        """Convert dictionary to readable text format."""
        text = ""
        for key, value in data.items():
            if isinstance(value, dict):
                text += "  " * indent + f"{key}:\n"
                text += self._dict_to_text(value, indent + 1)
            elif isinstance(value, list):
                text += "  " * indent + f"{key}:\n"
                for item in value:
                    if isinstance(item, dict):
                        text += self._dict_to_text(item, indent + 1)
                    else:
                        text += "  " * (indent + 1) + f"- {item}\n"
            else:
                text += "  " * indent + f"{key}: {value}\n"
        return text
    
    def _create_metadata(self, file_path: Path, document_type: DocumentType, content: str) -> DocumentMetadata:
        """Create metadata for the document."""
        file_stats = file_path.stat()
        
        # Extract engagement metrics for LinkedIn posts
        engagement_metrics = None
        if document_type == DocumentType.LINKEDIN_POST:
            engagement_metrics = self._extract_linkedin_metrics(content)
        
        # Generate summary for large documents
        summary = None
        if len(content) > 1000:
            summary = content[:500] + "..."
        
        return DocumentMetadata(
            id=str(uuid.uuid4()),
            title=file_path.stem,
            document_type=document_type,
            source_path=str(file_path),
            file_extension=file_path.suffix,
            file_size=file_stats.st_size,
            created_at=datetime.fromtimestamp(file_stats.st_ctime),
            updated_at=datetime.fromtimestamp(file_stats.st_mtime),
            word_count=len(content.split()),
            summary=summary,
            engagement_metrics=engagement_metrics,
            tags=self._extract_tags(file_path, content)
        )
    
    def _extract_linkedin_metrics(self, content: str) -> Optional[Dict[str, Any]]:
        """Extract engagement metrics from LinkedIn post content."""
        try:
            # This would be enhanced with actual LinkedIn API integration
            # For now, we'll look for common engagement patterns
            metrics = {}
            
            # Count hashtags
            hashtags = [word for word in content.split() if word.startswith('#')]
            metrics['hashtag_count'] = len(hashtags)
            
            # Estimate engagement based on content length and structure
            word_count = len(content.split())
            metrics['estimated_engagement'] = min(word_count / 10, 100)  # Simple heuristic
            
            return metrics
        except Exception:
            return None
    
    def _extract_tags(self, file_path: Path, content: str) -> List[str]:
        """Extract relevant tags from document."""
        tags = []
        
        # Add file type tag
        tags.append(f"file_type:{file_path.suffix}")
        
        # Add content-based tags
        content_lower = content.lower()
        
        # Technology tags
        tech_keywords = ["python", "javascript", "ai", "machine learning", "data science", "cloud", "aws", "azure"]
        for keyword in tech_keywords:
            if keyword in content_lower:
                tags.append(f"tech:{keyword}")
        
        # Industry tags
        industry_keywords = ["finance", "healthcare", "education", "retail", "manufacturing", "consulting"]
        for keyword in industry_keywords:
            if keyword in content_lower:
                tags.append(f"industry:{keyword}")
        
        # Content type tags
        if "project" in content_lower:
            tags.append("content:project")
        if "certification" in content_lower:
            tags.append("content:certification")
        if "achievement" in content_lower:
            tags.append("content:achievement")
        
        return tags 