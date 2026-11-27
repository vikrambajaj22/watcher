"""Shared OpenAI Responses API client and JSON generation."""

import openai

from app.config.settings import settings


def get_openai_client():
    return openai.OpenAI(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_API_BASE_URL,
        max_retries=5,
        timeout=60.0,
    )


def get_openai_json_response(
    model: str,
    messages: list[dict[str, str]],
    *,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    """Generate complete JSON text, rejecting truncated or refused responses."""
    effort = settings.LLM_REASONING_EFFORT
    options = {}
    if max_output_tokens is not None:
        options["max_output_tokens"] = max_output_tokens
    if temperature is not None and effort == "none":
        options["temperature"] = temperature

    with get_openai_client() as client:
        response = client.responses.create(
            model=model,
            input=messages,
            reasoning={"effort": effort},
            text={"format": {"type": "json_object"}},
            store=False,
            **options,
        )
    if response.status != "completed" or not response.output_text:
        raise ValueError("LLM did not return a complete JSON response")
    return response.output_text
