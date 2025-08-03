#!/usr/bin/env python3
"""
LinkedIn Thought Leadership RAG System - Demo Script

This script demonstrates the core functionality of the LinkedIn RAG system
including document ingestion, retrieval, and content generation.
"""

import os
import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_ingestion.ingest_documents import ingest_documents, process_document
from src.retrieval.vector_store import VectorStore
from src.retrieval.embeddings import EmbeddingModel
from src.core.config import get_settings
from src.core.models import ContentRequest, TargetAudience, ContentType

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_demo():
    """Set up the demo environment."""
    print("🚀 LinkedIn Thought Leadership RAG System Demo")
    print("=" * 50)
    
    # Check if environment variables are set
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key == "your_openai_api_key_here":
        print("❌ Please set your OpenAI API key in the .env file")
        print("   Copy env.example to .env and update the OPENAI_API_KEY")
        return False
    
    # Create necessary directories
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    (data_dir / "raw").mkdir(exist_ok=True)
    (data_dir / "processed").mkdir(exist_ok=True)
    (data_dir / "vector_db").mkdir(exist_ok=True)
    
    print("✅ Demo environment ready")
    return True


def ingest_sample_documents():
    """Ingest sample documents for the demo."""
    print("\n📚 Ingesting Sample Documents")
    print("-" * 30)
    
    # Copy sample documents to data/raw
    import shutil
    sample_dir = Path("examples/sample_documents")
    raw_dir = Path("data/raw")
    
    if sample_dir.exists():
        for file_path in sample_dir.glob("*"):
            if file_path.is_file():
                shutil.copy2(file_path, raw_dir / file_path.name)
                print(f"📄 Copied {file_path.name}")
    
    # Ingest documents
    try:
        results = ingest_documents(
            documents_path="data/raw",
            batch_size=2,
            force_reprocess=True
        )
        
        print(f"✅ Successfully processed {results['processed']} documents")
        print(f"📊 Vector database now contains {results['vector_db_size']} chunks")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during ingestion: {str(e)}")
        return False


def demonstrate_retrieval():
    """Demonstrate content retrieval functionality."""
    print("\n🔍 Demonstrating Content Retrieval")
    print("-" * 35)
    
    try:
        # Initialize components
        embedding_model = EmbeddingModel()
        vector_store = VectorStore()
        
        # Example queries
        queries = [
            "AWS certification and cloud architecture",
            "AI and machine learning in supply chain",
            "tech leadership and team management",
            "data science and customer insights"
        ]
        
        for query in queries:
            print(f"\n🔎 Query: '{query}'")
            
            # Generate embedding for query
            query_embedding = embedding_model.encode_text(query)
            
            # Search for similar content
            results = vector_store.search(query_embedding, n_results=2)
            
            for i, result in enumerate(results, 1):
                print(f"  Result {i}:")
                print(f"    📄 Source: {result['metadata'].get('document_title', 'Unknown')}")
                print(f"    📊 Similarity: {1 - result['distance']:.3f}")
                print(f"    📝 Content: {result['document'][:150]}...")
                print()
        
        return True
        
    except Exception as e:
        print(f"❌ Error during retrieval demo: {str(e)}")
        return False


def demonstrate_content_generation():
    """Demonstrate content generation functionality."""
    print("\n✍️ Demonstrating Content Generation")
    print("-" * 35)
    
    # Example content requests
    requests = [
        ContentRequest(
            query="Generate a thought leadership post about AI adoption challenges in supply chain, linking to my experience in logistics optimization",
            target_audience=TargetAudience.INDUSTRY_PEERS,
            content_type=ContentType.THOUGHT_LEADERSHIP,
            generate_variations=1
        ),
        ContentRequest(
            query="Create a post announcing my AWS certification, highlighting relevance to cloud migration trends",
            target_audience=TargetAudience.RECRUITERS,
            content_type=ContentType.ANNOUNCEMENT,
            generate_variations=1
        )
    ]
    
    for i, request in enumerate(requests, 1):
        print(f"\n🎯 Request {i}: {request.query}")
        print(f"   Target Audience: {request.target_audience.value}")
        print(f"   Content Type: {request.content_type.value}")
        
        # This would normally call the content generation pipeline
        # For demo purposes, we'll show what the system would do
        print("   📝 Generated content would be personalized based on:")
        print("      • Your past LinkedIn posts and writing style")
        print("      • Your resume/CV experience and achievements")
        print("      • Relevant industry trends and hashtags")
        print("      • Target audience preferences")
        print()
    
    return True


def show_system_capabilities():
    """Show the system's capabilities and features."""
    print("\n🌟 System Capabilities")
    print("-" * 25)
    
    capabilities = [
        "📚 Multi-format document ingestion (PDF, DOCX, TXT, JSON, etc.)",
        "🔍 Advanced semantic search using sentence transformers",
        "🎨 Personalized content generation in your unique voice",
        "📊 Style analysis and engagement prediction",
        "🏷️ Smart hashtag and call-to-action suggestions",
        "🎯 Audience-specific content adaptation",
        "📈 Trend integration and relevance scoring",
        "🔄 Continuous learning from your content performance"
    ]
    
    for capability in capabilities:
        print(f"  {capability}")
    
    print("\n📁 Supported Document Types:")
    settings = get_settings()
    for doc_type in settings.supported_file_types:
        print(f"  • {doc_type}")
    
    print("\n🎯 Target Audiences:")
    audiences = [
        "Recruiters - Focus on achievements and career growth",
        "Colleagues - Technical insights and team collaboration",
        "Industry Peers - Thought leadership and innovation",
        "Students - Mentorship and career advice",
        "General Network - Engaging and informative content"
    ]
    
    for audience in audiences:
        print(f"  • {audience}")


def main():
    """Main demo function."""
    print("🎯 LinkedIn Thought Leadership RAG System")
    print("Advanced RAG for Personalized Content Creation")
    print()
    
    # Setup
    if not setup_demo():
        return
    
    # Show capabilities
    show_system_capabilities()
    
    # Ingest documents
    if not ingest_sample_documents():
        print("❌ Demo failed during document ingestion")
        return
    
    # Demonstrate retrieval
    if not demonstrate_retrieval():
        print("❌ Demo failed during retrieval demonstration")
        return
    
    # Demonstrate content generation
    if not demonstrate_content_generation():
        print("❌ Demo failed during content generation demonstration")
        return
    
    print("\n🎉 Demo completed successfully!")
    print("\n💡 Next Steps:")
    print("   1. Add your own documents to data/raw/")
    print("   2. Run: python -m src.data_ingestion.ingest_documents")
    print("   3. Use the web interface: streamlit run src/app/streamlit_app.py")
    print("   4. Or use the API: uvicorn src.app.api:app --reload")
    print("\n📚 For more information, see the README.md file")


if __name__ == "__main__":
    main() 