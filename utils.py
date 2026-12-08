"""
Utility Functions - Custom Ollama Embeddings Implementation

This module provides a custom embeddings class for Ollama that uses HTTP requests
instead of the official Ollama Python client. This gives us more control and
better error handling for the RAG pipeline.

Why custom implementation?
- Better timeout handling for large documents
- Explicit error messages for debugging
- Compatible with LangChain's Embeddings interface
- Sends texts in batches
"""

import requests
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import OLLAMA_URL

EMBED_BATCH_SIZE = 32


class HttpOllamaEmbeddings(Embeddings):
    """
    Custom embeddings class for Ollama using HTTP REST API.
    
    This class implements LangChain's Embeddings interface to generate
    vector embeddings for text using a locally-hosted Ollama model.
    
    Usage:
        embeddings = HttpOllamaEmbeddings(model="all-minilm")
        vectors = embeddings.embed_documents(["text1", "text2"])
        query_vector = embeddings.embed_query("search query")
    """
    def __init__(self, model: str):
        self.model = model

    def _embed(self, texts):
        """
        Embeds a batch of texts with Ollama's /api/embed endpoint.

        Ollama cuts each input to the model's context length (256 tokens for all-minilm), so long
        handbook sections are embedded from their beginning, where the module name and code are.
        Errors are raised rather than turned into empty vectors, which ChromaDB would reject later
        with a much less helpful message.
        """
        try:
            response = requests.post(
                f"{OLLAMA_URL}/api/embed",
                json={"model": self.model, "input": texts},
                timeout=300,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            detail = e.response.text if e.response is not None else str(e)
            raise RuntimeError(f"Ollama embedding request to {OLLAMA_URL} failed: {detail}") from e
        return response.json()["embeddings"]

    def embed_documents(self, texts):
        """
        Generates embeddings for a list of documents.
        """
        vectors = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._embed(texts[i:i + EMBED_BATCH_SIZE]))
        return vectors

    def embed_query(self, text):
        """
        Generates an embedding for a single query.
        """
        return self._embed([text])[0]


def handbook_docs_for_module(vectorstore, retriever, module_code, module_name):
    """
    Returns the handbook section of one module, looked up by its module code.

    Searching with the module name instead returns several whole sections (about 20,000
    characters), which overflows the chat model's context so the relevant part gets cut off.
    Falls back to search when the handbook has no section with that code.
    """
    found = vectorstore.get(where={"code": module_code})
    if found["documents"]:
        return [Document(page_content=t, metadata=m) for t, m in zip(found["documents"], found["metadatas"])]
    return retriever.invoke(f"{module_code} {module_name}")
