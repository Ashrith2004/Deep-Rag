"""Thin LLM wrapper. All model calls go through generate(); config.PROVIDER picks Gemini or Ollama."""

import re
import time

import config


calls = 0   # generate() calls made by this process (callers diff it to count their own calls)


class DailyQuotaExceeded(Exception):
    """The provider's per-day request quota is used up; retrying today is pointless."""


def generate(
    prompt: str,
    model: str = config.QUALITY_MODEL,
    system: str | None = None,
    json_schema: dict | None = None,
    json_mode: bool = False,
    temperature: float | None = None,
) -> str:
    """Return the model's text response.

    json_schema: constrain output to this JSON schema (e.g. a pydantic model_json_schema()).
    json_mode:   request free-form JSON output (ignored if json_schema is given).
    temperature: None = the provider's configured default.
    """
    global calls
    calls += 1
    if config.PROVIDER == "gemini":
        return _gemini(prompt, model, system, json_schema, json_mode, temperature)
    if config.PROVIDER == "ollama":
        return _ollama(prompt, model, system, json_schema, json_mode, temperature)
    raise ValueError(f"unknown PROVIDER {config.PROVIDER!r}")


# --- Ollama ---

def _ollama(prompt, model, system, json_schema, json_mode, temperature) -> str:
    import ollama

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    fmt = json_schema if json_schema is not None else ("json" if json_mode else None)
    temp = config.OLLAMA_TEMPERATURE if temperature is None else temperature
    response = ollama.chat(
        model=model,
        messages=messages,
        format=fmt,
        options={"temperature": temp, "num_ctx": config.LLM_NUM_CTX},
    )
    return response.message.content


# --- Gemini ---

_client = None
_last_request = 0.0   # monotonic time of the previous request, for pacing


def _gemini_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client()   # reads GEMINI_API_KEY from the environment
    return _client


def _pace():
    """Sleep so requests are at least 60/RPM seconds apart."""
    global _last_request
    wait = 60 / config.GEMINI_RPM - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def _retry_delay(error) -> float | None:
    """The server-suggested retry delay from a 429 (RetryInfo, e.g. "37s"), if any."""
    match = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s", str(error))
    return float(match.group(1)) if match else None


def _gemini(prompt, model, system, json_schema, json_mode, temperature) -> str:
    from google.genai import errors, types

    temp = config.GEMINI_TEMPERATURE if temperature is None else temperature
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temp,
        response_mime_type="application/json" if (json_schema or json_mode) else None,
        response_json_schema=json_schema,
    )

    for attempt in range(config.GEMINI_MAX_RETRIES + 1):
        _pace()
        try:
            response = _gemini_client().models.generate_content(
                model=model, contents=prompt, config=cfg)
            return response.text
        except errors.APIError as e:
            retryable = e.code == 429 or (e.code is not None and e.code >= 500)
            if e.code == 429 and "PerDay" in str(e):
                raise DailyQuotaExceeded(str(e)) from e
            if not retryable or attempt == config.GEMINI_MAX_RETRIES:
                raise
            delay = _retry_delay(e) or min(60, 5 * 2 ** attempt)
            print(f"[llm] Gemini {e.code}, retrying in {delay:.0f}s "
                  f"(attempt {attempt + 1}/{config.GEMINI_MAX_RETRIES})")
            time.sleep(delay)
