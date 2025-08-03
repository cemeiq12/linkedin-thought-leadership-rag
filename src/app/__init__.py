"""
App module for LinkedIn Thought Leadership RAG System.

This module contains web interfaces and API endpoints for the system.
"""

from .streamlit_app import main as streamlit_main

__all__ = ["streamlit_main"] 