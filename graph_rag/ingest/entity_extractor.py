"""Entity extractor: uses an LLM (via litellm) to extract entities and relations from chunks.

The LLM is prompted to return JSON with entities and relations. The provider
is pluggable via config (ollama, openai, azure, anthropic, etc.).

A callable can be injected instead of using litellm, which is how tests
mock the LLM without real API calls.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

from graph_rag.models import Chunk, Entity, Relation
from graph_rag.store.graph_store import GraphStore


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
    ):
        self._graph = graph_store
        self._llm_callable = llm_callable
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call the LLM (or mock) and return the response text."""
        if self._llm_callable is not None:
            return self._llm_callable(system_prompt, user_prompt)

        import litellm
        response = litellm.completion(
            model=f"{self._provider}/{self._model}" if self._provider else self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_key=self._api_key,
            api_base=self._base_url,
            timeout=self._timeout,
        )
        return response.choices[0].message.content or ""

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

    def extract_from_chunks(self, chunks: list[Chunk]) -> tuple[int, int]:
        """Extract entities and relations from all chunks.

        Returns:
            (total_entities, total_relations) counts.
        """
        total_entities = 0
        total_relations = 0
        for chunk in chunks:
            entities, relations = self.extract_from_chunk(chunk)
            total_entities += len(entities)
            total_relations += len(relations)
        return total_entities, total_relations
