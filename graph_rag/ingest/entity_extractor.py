"""Entity extractor: uses an LLM (via litellm) to extract entities and relations from chunks.

The LLM is prompted to return JSON with entities and relations. The provider
is pluggable via config (ollama, openai, azure, anthropic, etc.).

A callable can be injected instead of using litellm, which is how tests
mock the LLM without real API calls.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Callable, Optional

from graph_rag.models import Chunk, Entity, Relation
from graph_rag.store.graph_store import GraphStore


def _is_rate_limit_error(error: Exception) -> bool:
    """Check if an error is a rate limit / resource exhaustion error."""
    error_str = str(error).lower()
    return any(s in error_str for s in (
        "resourceexhausted",
        "rate limit",
        "rate_limit",
        "429",
        "too many requests",
    ))


def _is_transient_error(error: Exception) -> bool:
    """Check if an error is a transient/network error worth retrying.

    Catches timeouts, connection resets, incomplete reads, and 5xx server
    errors. These are typically caused by temporary network issues or
    upstream provider instability (especially common with free-tier
    OpenRouter models).
    """
    error_str = str(error).lower()
    error_type = type(error).__name__.lower()

    # Network / connection transient errors
    if any(s in error_str or s in error_type for s in (
        "timeout",
        "timed out",
        "connection reset",
        "connection aborted",
        "connection error",
        "connectionclosed",
        "peer closed",
        "incomplete",
        "chunked read",
        "readtimeout",
        "connecttimeout",
        "apiconnectionerror",
        "apierror",
    )):
        return True

    # 5xx server errors (generic check on message content)
    if any(s in error_str for s in (
        "500",
        "502",
        "503",
        "504",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "internal server error",
    )):
        return True

    return False


def _is_auth_error(error: Exception) -> bool:
    """Check if an error is an authentication / authorization error."""
    error_str = str(error).lower()
    error_type = type(error).__name__.lower()
    return any(s in error_str or s in error_type for s in (
        "authenticationerror",
        "authentication",
        "auth",
        "401",
        "invalid api key",
        "unauthorized",
        "no cookie auth credentials",
        "missing authentication header",
        "permissiondenied",
    ))


EXTRACTION_PROMPT = """You are a documentation analysis assistant. Extract entities and their relationships from the following documentation chunk.

Return ONLY valid JSON with this structure (no markdown, no explanation):
{{
  "entities": [
    {{"name": "EntityName", "type": "concept|component|api|tool|config|protocol", "description": "Brief description"}}
  ],
  "relations": [
    {{"source": "EntityA", "target": "EntityB", "type": "uses|depends-on|extends|implements|references|configures"}}
  ]
}}

Documentation chunk (from {source_path}, section: {heading_path}):

{content}
"""


DEFAULT_SYSTEM = "You are a documentation analysis assistant that extracts structured entities and relations as JSON."


def _parse_llm_response(response_text: str) -> tuple[list[Entity], list[Relation]]:
    """Parse the LLM JSON response into Entity and Relation objects.

    Handles cases where the JSON is wrapped in markdown code fences or
    has trailing text.
    """
    text = response_text.strip()

    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        text = json_match.group(0)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [], []

    entities: list[Entity] = []
    for ent in data.get("entities", []):
        name = ent.get("name", "").strip()
        if not name:
            continue
        entities.append(Entity(
            name=name,
            type=ent.get("type", "concept"),
            description=ent.get("description", ""),
        ))

    relations: list[Relation] = []
    for rel in data.get("relations", []):
        source = rel.get("source", "").strip()
        target = rel.get("target", "").strip()
        if not source or not target:
            continue
        relations.append(Relation(
            source=source,
            target=target,
            type=rel.get("type", "references"),
        ))

    return entities, relations


class EntityExtractor:
    """Extracts entities and relations from chunks using an LLM.

    The LLM call is abstracted via a callable, allowing tests to inject
    a mock. In production, litellm.completion is used with the configured
    provider and model.
    """

    def __init__(
        self,
        graph_store: GraphStore,
        llm_callable: Optional[Callable[[str, str], str]] = None,
        provider: str = "ollama",
        model: str = "llama3.1",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 300,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        rate_limit_delay: float = 0.0,
        suppress_debug_info: bool = True,
    ):
        self._graph = graph_store
        self._llm_callable = llm_callable
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._rate_limit_delay = rate_limit_delay
        self._suppress_debug_info = suppress_debug_info

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call the LLM (or mock) and return the response text.

        Retries on rate limit / transient network errors with exponential
        backoff. Other errors (auth, bad request, etc.) are raised
        immediately.
        """
        if self._llm_callable is not None:
            for attempt in range(self._max_retries + 1):
                try:
                    return self._llm_callable(system_prompt, user_prompt)
                except Exception as e:
                    is_retryable = _is_rate_limit_error(e) or _is_transient_error(e)
                    if attempt < self._max_retries and is_retryable:
                        reason = "rate limited" if _is_rate_limit_error(e) else "transient error"
                        delay = self._retry_base_delay * (2 ** attempt)
                        print(
                            f"{datetime.now():%H:%M:%S} [RETRY] {reason}, "
                            f"waiting {delay}s (attempt {attempt + 1}/{self._max_retries})",
                            flush=True,
                        )
                        time.sleep(delay)
                        continue
                    raise
            # unreachable
            return ""

        import litellm
        litellm.suppress_debug_info = self._suppress_debug_info
        model_str = f"{self._provider}/{self._model}" if self._provider else self._model

        for attempt in range(self._max_retries + 1):
            try:
                response = litellm.completion(
                    model=model_str,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    api_key=self._api_key,
                    api_base=self._base_url,
                    timeout=self._timeout,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                is_retryable = _is_rate_limit_error(e) or _is_transient_error(e)
                if attempt < self._max_retries and is_retryable:
                    reason = "rate limited" if _is_rate_limit_error(e) else "transient error"
                    delay = self._retry_base_delay * (2 ** attempt)
                    print(
                        f"{datetime.now():%H:%M:%S} [RETRY] {reason}, "
                        f"waiting {delay}s (attempt {attempt + 1}/{self._max_retries})",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                raise

    def validate_llm(self) -> tuple[bool, str]:
        """Ping the LLM with a minimal prompt to validate the API key.

        Returns:
            (success, error_message). On success, error_message is empty.
            On auth failure, error_message describes the issue.
            Non-auth errors (rate limit, network, mock failures) do not
            block ingestion — the key might be fine.
        """
        if self._llm_callable is not None:
            try:
                self._llm_callable("test", "ping")
                return True, ""
            except Exception as e:
                if _is_auth_error(e):
                    return False, f"Authentication failed: {str(e)[:300]}"
                return True, ""

        try:
            self._call_llm("test", "ping")
            return True, ""
        except Exception as e:
            if _is_auth_error(e):
                return False, f"Authentication failed: {str(e)[:300]}"
            return True, ""

    def extract_from_chunk(self, chunk: Chunk) -> tuple[list[Entity], list[Relation]]:
        """Extract entities and relations from a single chunk.

        Returns the extracted entities and relations. They are also added
        to the graph store (with mention edges from the chunk).
        """
        heading_str = " > ".join(chunk.heading_path) if chunk.heading_path else "(untitled)"
        prompt = EXTRACTION_PROMPT.format(
            source_path=chunk.source_path,
            heading_path=heading_str,
            content=chunk.content,
        )

        response_text = self._call_llm(DEFAULT_SYSTEM, prompt)
        entities, relations = _parse_llm_response(response_text)

        for entity in entities:
            entity.source_chunks = [chunk.chunk_id]
            self._graph.add_entity(entity)
            self._graph.add_mention(chunk.chunk_id, entity.name)

        for relation in relations:
            relation.source_chunks = [chunk.chunk_id]
            self._graph.add_relation(relation)

        return entities, relations

    def extract_from_chunks(self, chunks: list[Chunk]) -> tuple[int, int, list[str]]:
        """Extract entities and relations from all chunks.

        Per-chunk fault tolerance: if a chunk fails extraction after all
        retries (transient errors, LLM failures, etc.), it is logged and
        skipped. The remaining chunks are still processed.

        Returns:
            (total_entities, total_relations, failed_chunk_ids) where
            failed_chunk_ids is the list of chunk IDs that could not be
            extracted.
        """
        total_entities = 0
        total_relations = 0
        failed_chunks: list[str] = []
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            try:
                entities, relations = self.extract_from_chunk(chunk)
                total_entities += len(entities)
                total_relations += len(relations)
            except Exception as e:
                failed_chunks.append(chunk.chunk_id)
                print(
                    f"{datetime.now():%H:%M:%S} [CHUNK_FAILED] {chunk.chunk_id} "
                    f"({chunk.source_path}): {type(e).__name__}: {str(e)[:200]}",
                    flush=True,
                )
            should_log = (total <= 50) or ((i + 1) % 10 == 0) or (i == total - 1)
            if should_log:
                print(
                    f"{datetime.now():%H:%M:%S} [EXTRACT] {i + 1}/{total} — "
                    f"entities={total_entities}, relations={total_relations}, "
                    f"failed={len(failed_chunks)}",
                    flush=True,
                )
            if self._rate_limit_delay and i < total - 1:
                time.sleep(self._rate_limit_delay)
        return total_entities, total_relations, failed_chunks
