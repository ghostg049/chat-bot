"""
tests/conftest.py
------------------
pytest configuration: ensures the project root is on sys.path so that
'import config', 'from services.X import Y' etc. work from any directory.
"""
import sys
import os

# Add the rag_chatbot project root to Python's import path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
