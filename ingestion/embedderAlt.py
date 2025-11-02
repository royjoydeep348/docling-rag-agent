"""
Document embedding generation for vector search.
Supports both OpenAI and Gemini (Google Generative AI).
"""

import os
import asyncio
import logging
from typing import List
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Flexible imports for API errors
try:
    from openai import RateLimitError, APIError
except ImportError:
    from google.api_core.exceptions import ResourceExhausted as RateLimitError
    from google.api_core.exceptions import GoogleAPIError as APIError

# Flexible provider imports
try:
    from ..utils.providers import get_embedding_client, get_embedding_model
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils.providers import get_embedding_client, get_embedding_model

# Gemini import
import google.generativeai as genai

from ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)

# Initialize provider and client
PROVIDER = os.getenv("EMBEDDING_PROVIDER", "gemini").lower()
EMBEDDING_MODEL = get_embedding_model()
embedding_client = None

# Configure Gemini
if PROVIDER == "gemini":
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
else:
    embedding_client = get_embedding_client()


class EmbeddingGenerator:
    
    """Generates embeddings for document chunks using OpenAI or Gemini."""
    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        batch_size: int = 100,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Model-specific configurations
        self.model_configs = {
            # OpenAI models
            "text-embedding-3-small": {"dimensions": 1536, "max_tokens": 8191},
            "text-embedding-3-large": {"dimensions": 3072, "max_tokens": 8191},
            "text-embedding-ada-002": {"dimensions": 1536, "max_tokens": 8191},
            # Gemini embedding model
            "models/embedding-001": {"dimensions": 768, "max_tokens": 8191},
        }

        if model not in self.model_configs:
            logger.warning(f"Unknown model {model}, using default config")
            self.config = {"dimensions": 1536, "max_tokens": 8191}
        else:
            self.config = self.model_configs[model]

    # --- OpenAI embedding ---
    async def _generate_embedding_openai(self, text: str) -> List[float]:
        response = await embedding_client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding

    # --- Gemini embedding ---
    async def _generate_embedding_gemini(self, text: str) -> List[float]:
        try:
            result = await asyncio.to_thread(
                genai.embed_content,
                model=self.model,
                content=text,
                task_type="retrieval_document"
            )
            return result["embedding"]
        except Exception as e:
            logger.error(f"Gemini embedding failed for text: {e}")
            return [0.0] * self.config["dimensions"]

    # --- Single text embedding ---
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        if not text or not text.strip():
            return [0.0] * self.config["dimensions"]

        # Truncate if too long
        if len(text) > self.config["max_tokens"] * 4:
            text = text[:self.config["max_tokens"] * 4]

        for attempt in range(self.max_retries):
            try:
                if PROVIDER == "gemini":
                    return await self._generate_embedding_gemini(text)
                else:
                    return await self._generate_embedding_openai(text)

            except RateLimitError:
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit. Retrying in {delay}s...")
                await asyncio.sleep(delay)

            except APIError as e:
                logger.error(f"API error: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

    # --- Batch embedding ---
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if PROVIDER == "openai":
            return await self._generate_batch_openai(texts)
        else:
            return await self._generate_batch_gemini(texts)

    async def _generate_batch_openai(self, texts: List[str]) -> List[List[float]]:
        processed_texts = [
            (t[:self.config["max_tokens"] * 4] if t else "") for t in texts
        ]
        for attempt in range(self.max_retries):
            try:
                response = await embedding_client.embeddings.create(
                    model=self.model,
                    input=processed_texts
                )
                return [data.embedding for data in response.data]
            except RateLimitError:
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit, retrying batch in {delay}s")
                await asyncio.sleep(delay)
            except APIError as e:
                logger.error(f"API error in batch: {e}")
                if attempt == self.max_retries - 1:
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)
            except Exception as e:
                logger.error(f"Unexpected error in batch embedding: {e}")
                if attempt == self.max_retries - 1:
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)

    async def _generate_batch_gemini(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        for text in texts:
            embedding = await self._generate_embedding_gemini(text)
            embeddings.append(embedding)
            await asyncio.sleep(0.05)
        return embeddings

    async def _process_individually(self, texts: List[str]) -> List[List[float]]:
        """Fallback to processing texts one by one."""
        results = []
        for text in texts:
            try:
                emb = await self.generate_embedding(text)
                results.append(emb)
            except Exception as e:
                logger.error(f"Failed to process text individually: {e}")
                results.append([0.0] * self.config["dimensions"])
        return results
    # --- Compatibility aliases for existing code ---

    
    async def embed_query(self, text: str):
        """Alias for generate_embedding() for backward compatibility."""
        return await self.generate_embedding(text)

    async def embed(self, texts):
        """Alias for batch or single embedding depending on input."""
        if isinstance(texts, str):
            return await self.generate_embedding(texts)
        elif isinstance(texts, list):
            return await self.generate_embeddings_batch(texts)
        else:
            raise TypeError(f"Expected str or list, got {type(texts).__name__}")
    
def create_embedder():
    """
    Factory wrapper for compatibility with existing pipeline code.
    Returns an EmbeddingGenerator instance.
    """
    return EmbeddingGenerator()
    