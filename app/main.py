"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="LLM Gateway",
    version="0.1.0",
    description="OpenAI-compatible gateway for Groq and Gemini.",
)
