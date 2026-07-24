"""Annotator: LLM-assisted annotation creation.

When a user tells the LLM 'about X, annotate that Y', the Annotator
class interprets the annotation text and context to:

1. Extract entities and relations from the annotation text
2. Identify which existing graph entities the annotation is about

If explicit entity names are provided, the LLM call is skipped (fast path).

The LLM call is abstracted via a callable (same pattern as EntityExtractor),
allowing tests to inject a mock without real API calls.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Callable, Optional

from graph_rag.ingest.entity_extractor import _is_auth_error, _is_rate_limit_error, _is_transient_error
from graph_rag.models import Entity, Relation
from graph_rag.store.graph_store import GraphStore


ANNOTATION_PROMPT = """You are a documentation annotation assistant. The user provides an annotation and context about what it concerns.

Your task:
1. Extract entities and relations from the annotation text
2. Identify which existing entities this annotation is about (match against the context and the existing entities list)

Return ONLY valid JSON with this structure (no markdown, no explanation):
{{
  "entities": [
    {{"name": "EntityName", "type": "concept|component|api|tool|config|protocol", "description": "Brief description"}}
  ],
  "relations": [
    {{"source": "EntityA", "target": "EntityB", "type": "uses|depends-on|extends|implements|references|configures"}}
  ],
  "target_entities": ["EntityName1", "EntityName2"]
}}

Annotation text: {text}
Context (what this is about): {about}
Existing entities in graph: {existing_entities}
"""

ANNOTATION_SYSTEM = "You are a documentation annotation assistant that extracts structured entities, relations, and target entity links as JSON."


def _parse_annotation_response(
    response_text: str,
) -> tuple[list[Entity], list[Relation], list[str]]:
    """Parse the LLM JSON response into Entity, Relation, and target entity names.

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
        return [], [], []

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

    target_entities: list[str] = []
    for name in data.get("target_entities", []):
        if isinstance(name, str) and name.strip():
            target_entities.append(name.strip())

    return entities, relations, target_entities


class Annotator:
    """Creates annotations by interpreting user-provided text and context.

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
            block — the key might be fine.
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

    def interpret(
        self,
        text: str,
        about: str,
        explicit_targets: Optional[list[str]] = None,
    ) -> tuple[list[Entity], list[Relation], list[str]]:
        """Interpret an annotation and return entities, relations, and targets.

        If explicit_targets is provided, the LLM call is skipped and only
        entity/relation extraction from the text is performed (still via
        LLM if available, or empty if no LLM).

        Args:
            text: The annotation text.
            about: Context describing what the annotation is about.
            explicit_targets: Entity names to link directly (skips LLM
                target resolution).

        Returns:
            (extracted_entities, extracted_relations, target_entity_names)
        """
        if explicit_targets is not None:
            return [], [], list(explicit_targets)

        existing_entities = self._graph.get_all_entity_names()
        prompt = ANNOTATION_PROMPT.format(
            text=text,
            about=about,
            existing_entities=", ".join(existing_entities) if existing_entities else "(none)",
        )

        response_text = self._call_llm(ANNOTATION_SYSTEM, prompt)
        entities, relations, target_entities = _parse_annotation_response(
            response_text
        )

        return entities, relations, target_entities
