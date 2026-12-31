"""Hosted LLM + embedding clients (Gemini by default, DeepSeek optional for chat)."""
import logging
import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

from . import config

log = logging.getLogger("llm")


@lru_cache
def chat_model():
    if config.LLM_PROVIDER == "deepseek":
        from langchain_openai import ChatOpenAI  # DeepSeek exposes an OpenAI-compatible API
        return ChatOpenAI(model=config.DEEPSEEK_MODEL, api_key=config.DEEPSEEK_API_KEY,
                          base_url="https://api.deepseek.com", temperature=0.2, max_retries=6)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=config.GOOGLE_API_KEY, temperature=0.2,
                                  max_retries=6)  # retry 429/503 (free tier, busy model)


def _genai():
    return genai.Client(api_key=config.GOOGLE_API_KEY)


def _embed_batch(client, batch, task, tries=8):
    for attempt in range(tries):
        try:
            r = client.models.embed_content(
                model=config.EMBED_MODEL, contents=batch,
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM))
            return [e.values for e in r.embeddings]
        except errors.ClientError as e:
            # free tier: 30k embedding tokens per minute -> wait for the quota window and retry
            if e.code != 429 or attempt == tries - 1:
                raise
            log.info("embedding rate limit hit, waiting 40 s")
            time.sleep(40)


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    # keep a reference to the client: a temporary genai.Client is garbage-collected
    # (and its HTTP connection closed) while the request is still running
    client = _genai()
    out = []
    for i in range(0, len(texts), 50):  # ~50 chunks ≈ 12k tokens per request
        out += _embed_batch(client, texts[i:i + 50], task)
    return out
