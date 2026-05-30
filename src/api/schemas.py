"""Simple data shapes for a future inference API."""

from dataclasses import dataclass


@dataclass
class GenerationRequest:
    """Input data needed for text generation."""

    prompt: str
    max_new_tokens: int = 20
    temperature: float = 0.8


@dataclass
class GenerationResponse:
    """Output returned by a text-generation endpoint."""

    generated_text: str

