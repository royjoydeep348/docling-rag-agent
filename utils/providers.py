"""
Simplified provider configuration for OpenAI models only.
"""

import os
from typing import Optional
# from pydantic_ai.models.openai import OpenAIModel
# from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
import openai
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()


# def get_llm_model() -> OpenAIModel:
def get_llm_model() -> GoogleModel:
    """
    Get LLM model configuration for OpenAI.
    
    Returns:
        Configured OpenAI model
    """
    llm_choice = os.getenv('LLM_CHOICE', 'gemini-2.5-flash')
    api_key = os.getenv('GEMINI_API_KEY')
    
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required")
    
    # return OpenAIModel(llm_choice, provider=OpenAIProvider(api_key=api_key))
    return GoogleModel(llm_choice, provider=GoogleModel(api_key=api_key))


# def get_embedding_client() -> openai.AsyncOpenAI:
def get_embedding_client():
    """Return Google Gemini embedding client."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required")
    
    genai.configure(api_key=api_key)
    return genai


def get_embedding_model() -> str:
    """Return Gemini embedding model name."""
    # "text-embedding-004" is the correct Gemini embedding model
    return os.getenv("EMBEDDING_MODEL", "text-embedding-004")

def get_ingestion_model() -> GoogleModel:
    """
    Get model for ingestion tasks (uses same model as main LLM).
    
    Returns:
        Configured model for ingestion tasks
    """
    return get_llm_model()


def validate_configuration() -> bool:
    """
    Validate that required environment variables are set.
    
    Returns:
        True if configuration is valid
    """
    required_vars = [
        'GEMINI_API_KEY',
        'DATABASE_URL'
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        print(f"Missing required environment variables: {', '.join(missing_vars)}")
        return False
    
    return True


def get_model_info() -> dict:
    """
    Get information about current model configuration.
    
    Returns:
        Dictionary with model configuration info
    """
    return {
        "llm_provider": "gemini",
        "llm_model": os.getenv('LLM_CHOICE', 'gemini-2.5-flash'),
        "embedding_provider": "gemini",
        "embedding_model": get_embedding_model(),
    }