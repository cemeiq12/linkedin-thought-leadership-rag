"""
Streamlit web interface for LinkedIn Thought Leadership RAG System.

This module provides a user-friendly web interface for interacting with
the LinkedIn RAG system for content generation and document management.
"""

import streamlit as st
import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from src.core.config import get_settings
from src.core.models import ContentRequest, TargetAudience, ContentType, PostStyle
from src.retrieval.vector_store import VectorStore
from src.retrieval.embeddings import EmbeddingModel
from src.retrieval.retriever import AdvancedRetriever
from src.data_ingestion.ingest_documents import ingest_documents


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="LinkedIn Thought Leadership RAG",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🚀 LinkedIn Thought Leadership RAG System")
    st.markdown("Advanced RAG for Personalized Content Creation")
    
    # Initialize session state
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if 'embedding_model' not in st.session_state:
        st.session_state.embedding_model = EmbeddingModel()
    if 'retriever' not in st.session_state:
        st.session_state.retriever = AdvancedRetriever()
    
    # Sidebar
    with st.sidebar:
        st.header("📚 Document Management")
        
        # Document ingestion
        st.subheader("Ingest Documents")
        uploaded_files = st.file_uploader(
            "Upload your documents",
            type=['pdf', 'docx', 'txt', 'json', 'md'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("📥 Ingest Documents"):
                with st.spinner("Processing documents..."):
                    # Save uploaded files
                    raw_dir = Path("data/raw")
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    
                    for uploaded_file in uploaded_files:
                        file_path = raw_dir / uploaded_file.name
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getvalue())
                    
                    # Ingest documents
                    try:
                        results = ingest_documents(
                            documents_path="data/raw",
                            batch_size=5,
                            force_reprocess=True
                        )
                        st.success(f"✅ Successfully processed {results['processed']} documents")
                        st.info(f"📊 Vector database now contains {results['vector_db_size']} chunks")
                    except Exception as e:
                        st.error(f"❌ Error during ingestion: {str(e)}")
        
        # System status
        st.subheader("📊 System Status")
        try:
            stats = st.session_state.vector_store.get_collection_stats()
            st.metric("Total Documents", stats.get('total_documents', 0))
            
            if 'document_types' in stats:
                st.write("**Document Types:**")
                for doc_type, count in stats['document_types'].items():
                    st.write(f"• {doc_type}: {count}")
        except Exception as e:
            st.error(f"Error getting stats: {str(e)}")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎯 Content Generation", "🔍 Content Search", "📈 Analytics"])
    
    with tab1:
        st.header("🎯 Generate LinkedIn Content")
        
        # Content request form
        with st.form("content_generation"):
            col1, col2 = st.columns(2)
            
            with col1:
                query = st.text_area(
                    "What would you like to post about?",
                    placeholder="e.g., Generate a thought leadership post about AI adoption challenges in supply chain, linking to my experience in logistics optimization",
                    height=100
                )
                
                target_audience = st.selectbox(
                    "Target Audience",
                    options=[audience.value for audience in TargetAudience],
                    index=4  # Default to professional_network
                )
                
                content_type = st.selectbox(
                    "Content Type",
                    options=[content_type.value for content_type in ContentType],
                    index=0  # Default to thought_leadership
                )
            
            with col2:
                post_style = st.selectbox(
                    "Writing Style",
                    options=[style.value for style in PostStyle],
                    index=0  # Default to professional
                )
                
                max_length = st.slider(
                    "Maximum Length (characters)",
                    min_value=100,
                    max_value=3000,
                    value=1300,
                    step=100
                )
                
                include_hashtags = st.checkbox("Include hashtag suggestions", value=True)
                include_call_to_action = st.checkbox("Include call to action", value=True)
                generate_variations = st.slider("Number of variations", 1, 5, 1)
            
            submitted = st.form_submit_button("🚀 Generate Content")
            
            if submitted and query:
                with st.spinner("Generating personalized content..."):
                    try:
                        # Create content request
                        request = ContentRequest(
                            query=query,
                            target_audience=TargetAudience(target_audience),
                            content_type=ContentType(content_type),
                            post_style=PostStyle(post_style),
                            max_length=max_length,
                            include_hashtags=include_hashtags,
                            include_call_to_action=include_call_to_action,
                            generate_variations=generate_variations
                        )
                        
                        # Retrieve relevant content
                        relevant_content = st.session_state.retriever.retrieve_relevant_content(
                            query=query,
                            target_audience=target_audience,
                            content_type=content_type
                        )
                        
                        # Retrieve style examples
                        style_examples = st.session_state.retriever.retrieve_style_examples(
                            target_audience=target_audience,
                            content_type=content_type
                        )
                        
                        # Retrieve personal context
                        personal_context = st.session_state.retriever.retrieve_personal_context(query)
                        
                        # Display results
                        st.success("✅ Content generated successfully!")
                        
                        # Show retrieved content
                        with st.expander("🔍 Retrieved Content"):
                            for i, content in enumerate(relevant_content[:3], 1):
                                st.write(f"**Source {i}:** {content.source_document}")
                                st.write(f"**Relevance:** {content.relevance_score:.3f}")
                                st.write(f"**Content:** {content.content[:200]}...")
                                st.divider()
                        
                        # Show style examples
                        if style_examples:
                            with st.expander("🎨 Style Examples"):
                                for i, example in enumerate(style_examples[:2], 1):
                                    st.write(f"**Example {i}:**")
                                    st.write(f"**Engagement Score:** {example.engagement_score:.3f}")
                                    st.write(f"**Content:** {example.post_text[:200]}...")
                                    st.divider()
                        
                        # Show personal context
                        if any(personal_context.values()):
                            with st.expander("👤 Personal Context"):
                                for key, items in personal_context.items():
                                    if items:
                                        st.write(f"**{key.title()}:**")
                                        for item in items[:3]:
                                            st.write(f"• {item}")
                                        st.divider()
                        
                        # Placeholder for generated content
                        st.subheader("📝 Generated Content")
                        st.info("Content generation pipeline would create personalized posts here based on the retrieved information.")
                        
                    except Exception as e:
                        st.error(f"❌ Error generating content: {str(e)}")
    
    with tab2:
        st.header("🔍 Search Your Knowledge Base")
        
        search_query = st.text_input(
            "Search for content in your knowledge base",
            placeholder="e.g., AWS certification, AI projects, leadership experience"
        )
        
        if search_query:
            with st.spinner("Searching..."):
                try:
                    # Generate embedding for search
                    query_embedding = st.session_state.embedding_model.encode_text(search_query)
                    
                    # Search vector store
                    results = st.session_state.vector_store.search(
                        query_embedding, 
                        n_results=5
                    )
                    
                    st.success(f"Found {len(results)} relevant results")
                    
                    for i, result in enumerate(results, 1):
                        with st.expander(f"Result {i}: {result['metadata'].get('document_title', 'Unknown')}"):
                            st.write(f"**Source:** {result['metadata'].get('document_title', 'Unknown')}")
                            st.write(f"**Type:** {result['metadata'].get('document_type', 'Unknown')}")
                            st.write(f"**Similarity:** {(1 - result['distance']):.3f}")
                            st.write(f"**Content:** {result['document']}")
                            
                            # Show metadata
                            if result['metadata'].get('tags'):
                                st.write(f"**Tags:** {', '.join(result['metadata']['tags'])}")
                            
                            if result['metadata'].get('engagement_metrics'):
                                metrics = result['metadata']['engagement_metrics']
                                st.write(f"**Engagement:** {metrics.get('likes', 0)} likes, {metrics.get('comments', 0)} comments")
                
                except Exception as e:
                    st.error(f"❌ Error searching: {str(e)}")
    
    with tab3:
        st.header("📈 Analytics & Insights")
        
        try:
            stats = st.session_state.vector_store.get_collection_stats()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Documents", stats.get('total_documents', 0))
            
            with col2:
                st.metric("Document Types", len(stats.get('document_types', {})))
            
            with col3:
                # Calculate average engagement if available
                st.metric("System Status", "🟢 Active")
            
            # Document type distribution
            if 'document_types' in stats:
                st.subheader("📊 Document Type Distribution")
                doc_types = list(stats['document_types'].keys())
                doc_counts = list(stats['document_types'].values())
                
                import plotly.express as px
                fig = px.pie(
                    values=doc_counts, 
                    names=doc_types, 
                    title="Document Types in Knowledge Base"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # System recommendations
            st.subheader("💡 System Recommendations")
            
            if stats.get('total_documents', 0) < 5:
                st.warning("⚠️ Consider adding more documents to improve content generation quality.")
                st.info("💡 Add your LinkedIn posts, resume, articles, and other professional documents.")
            
            if stats.get('total_documents', 0) > 0:
                st.success("✅ Your knowledge base is ready for content generation!")
                st.info("💡 Try generating content in the Content Generation tab.")
        
        except Exception as e:
            st.error(f"❌ Error loading analytics: {str(e)}")


if __name__ == "__main__":
    main() 