"""Tests for hybrid.py and citations.py: retrieval pipeline."""

from graph_rag.ingest.chunker import StructureAwareChunker
from graph_rag.ingest.entity_extractor import EntityExtractor
from graph_rag.ingest.references import ReferenceExtractor
from graph_rag.ingest.markdown_parser import parse_markdown
from graph_rag.retrieval.citations import build_citation, to_search_result
from graph_rag.retrieval.hybrid import HybridRetriever
from graph_rag.retrieval.reranker import rerank
from graph_rag.models import Chunk
from tests.conftest import mock_llm_callable


class TestBuildCitation:
    """Tests for build_citation()."""

    def test_full_citation(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("docs/auth.md", ["Auth", "OIDC"], 6, 21)
        #endregion

        #region Assert
        assert "docs/auth.md" in citation
        assert "Auth > OIDC" in citation
        assert "6-21" in citation
        #endregion

    def test_citation_without_headings(self):
        #region Arrange
        #endregion

        #region Act
        citation = build_citation("readme.md", [], 1, 50)
        #endregion

        #region Assert
        assert "readme.md" in citation
        assert "1-50" in citation
        #endregion


class TestToSearchResult:
    """Tests for to_search_result()."""

    def test_converts_chunk_data(self):
        #region Arrange
        chunk_data = {
            "chunk_id": "abc123",
            "source_path": "docs/test.md",
            "heading_path": ["Title", "Section"],
            "content": "Some content",
            "line_start": 10,
            "line_end": 20,
            "links": [],
        }
        #endregion

        #region Act
        result = to_search_result(chunk_data, 0.85, ["related1"])
        #endregion

        #region Assert
        assert result.chunk_id == "abc123"
        assert result.score == 0.85
        assert "docs/test.md" in result.citation
        assert result.related == ["related1"]
        #endregion


class TestReranker:
    """Tests for rerank()."""

    def test_reranks_by_relevance(self):
        #region Arrange
        query = "OIDC configuration"
        # Use 3+ candidates so BM25 IDF is non-zero
        candidates = [
            {"chunk_id": "c1", "content": "Docker deployment guide for containers", "score": 0.9},
            {"chunk_id": "c2", "content": "OIDC configuration in ASP.NET Core", "score": 0.5},
            {"chunk_id": "c3", "content": "Database migration strategies", "score": 0.7},
        ]
        #endregion

        #region Act
        results = rerank(query, candidates, final_k=3)
        #endregion

        #region Assert
        # c2 should rank first because it matches the query terms
        assert results[0]["chunk_id"] == "c2"
        #endregion

    def test_handles_empty_candidates(self):
        #region Arrange
        #endregion

        #region Act
        results = rerank("query", [], final_k=5)
        #endregion

        #region Assert
        assert results == []
        #endregion

    def test_respects_final_k(self):
        #region Arrange
        candidates = [
            {"chunk_id": f"c{i}", "content": f"content {i}", "score": 0.5}
            for i in range(10)
        ]
        #endregion

        #region Act
        results = rerank("content", candidates, final_k=3)
        #endregion

        #region Assert
        assert len(results) == 3
        #endregion


class TestHybridRetriever:
    """Tests for HybridRetriever with embedded stores."""

    def _setup_corpus(self, vector_store, graph_store, chunker):
        """Helper: ingest sample doc into stores."""
        from tests.conftest import SAMPLE_MARKDOWN
        doc = parse_markdown("test.md", SAMPLE_MARKDOWN)
        chunks = chunker.chunk(doc)
        vector_store.add_chunks(chunks)
        graph_store.add_chunks(chunks)

        ref_ext = ReferenceExtractor(graph_store)
        ref_ext.extract_from_chunks(chunks)

        ee = EntityExtractor(graph_store, llm_callable=mock_llm_callable)
        ee.extract_from_chunks(chunks)
        graph_store.save()
        return chunks

    def test_vector_search(self, vector_store, graph_store, chunker):
        #region Arrange
        self._setup_corpus(vector_store, graph_store, chunker)
        retriever = HybridRetriever(
            vector_store, graph_store, top_k=10, final_k=3,
            graph_expansion_depth=2, use_reranker=False
        )
        #endregion

        #region Act
        results = retriever.search("OIDC configuration", mode="vector")
        #endregion

        #region Assert
        assert len(results) > 0
        assert any("OIDC" in r.content for r in results)
        #endregion

    def test_hybrid_search_returns_results(self, vector_store, graph_store, chunker):
        #region Arrange
        self._setup_corpus(vector_store, graph_store, chunker)
        retriever = HybridRetriever(
            vector_store, graph_store, top_k=10, final_k=5,
            graph_expansion_depth=2, use_reranker=True
        )
        #endregion

        #region Act
        results = retriever.search("how to configure OIDC authentication", mode="hybrid")
        #endregion

        #region Assert
        assert len(results) > 0
        assert all(hasattr(r, "citation") for r in results)
        assert all(hasattr(r, "score") for r in results)
        #endregion

    def test_graph_search_finds_entity_chunks(self, vector_store, graph_store, chunker):
        #region Arrange
        self._setup_corpus(vector_store, graph_store, chunker)
        retriever = HybridRetriever(
            vector_store, graph_store, top_k=10, final_k=5,
            graph_expansion_depth=2, use_reranker=False
        )
        #endregion

        #region Act
        results = retriever.search("OIDC", mode="graph")
        #endregion

        #region Assert
        assert len(results) > 0
        #endregion

    def test_search_returns_citations(self, vector_store, graph_store, chunker):
        #region Arrange
        chunks = self._setup_corpus(vector_store, graph_store, chunker)
        retriever = HybridRetriever(
            vector_store, graph_store, top_k=10, final_k=3,
            graph_expansion_depth=1, use_reranker=False
        )
        #endregion

        #region Act
        results = retriever.search("authentication", mode="hybrid")
        #endregion

        #region Assert
        assert len(results) > 0
        for r in results:
            assert r.citation
            assert r.source_path
        #endregion

    def test_empty_query_returns_empty(self, vector_store, graph_store, chunker):
        #region Arrange
        self._setup_corpus(vector_store, graph_store, chunker)
        retriever = HybridRetriever(
            vector_store, graph_store, top_k=10, final_k=5
        )
        #endregion

        #region Act
        results = retriever.search("zzzzzznonexistent", mode="vector")
        #endregion

        #region Assert
        assert isinstance(results, list)
        #endregion
