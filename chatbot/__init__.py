"""Mastishka assistant package — Offline Hybrid Retrieval Q&A assistant for NeuroScan AI."""

from .knowledge_base import SUGGESTED_QUESTIONS
from .mastishka import ASSISTANT_NAME, get_response, get_response_dict
from .retriever import KnowledgeRetriever, get_retriever

__all__ = [
    "ASSISTANT_NAME",
    "get_response",
    "get_response_dict",
    "SUGGESTED_QUESTIONS",
    "KnowledgeRetriever",
    "get_retriever",
]
