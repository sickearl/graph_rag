"""Tests for pdf_parser.py."""

from graph_rag.ingest.pdf_parser import parse_pdf


class TestParsePdf:
    """Tests for parse_pdf() function."""

    def test_parses_simple_pdf(self, tmp_dir):
        #region Arrange
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.pdfgen import canvas
        except ImportError:
            import pytest
            pytest.skip("reportlab not installed")

        pdf_path = tmp_dir / "test.pdf"
        c = canvas.Canvas(str(pdf_path), pagesize=letter)
        c.drawString(100, 700, "Hello PDF World")
        c.showPage()
        c.drawString(100, 700, "Second page content")
        c.showPage()
        c.save()
        #endregion

        #region Act
        doc = parse_pdf(str(pdf_path))
        #endregion

        #region Assert
        assert doc.source_type == "pdf"
        assert "Hello PDF World" in doc.raw_content
        assert "Second page content" in doc.raw_content
        assert doc.metadata["page_count"] == 2
        #endregion
