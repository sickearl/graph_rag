"""Tests for docstring_parser.py."""

from graph_rag.ingest.docstring_parser import parse_docstrings


class TestParseDocstrings:
    """Tests for parse_docstrings() function."""

    def test_extracts_module_docstring(self):
        #region Arrange
        source = '''"""Module docstring."""

def foo():
    pass
'''
        #endregion

        #region Act
        doc = parse_docstrings("mymod.py", source)
        #endregion

        #region Assert
        assert "Module docstring." in doc.raw_content
        #endregion

    def test_extracts_function_docstring(self):
        #region Arrange
        source = '''"""Module."""

def my_func(arg1, arg2):
    """Does something useful.

    Args:
        arg1: First arg.
    """
    pass
'''
        #endregion

        #region Act
        doc = parse_docstrings("mymod.py", source)
        #endregion

        #region Assert
        assert "def my_func(arg1, arg2)" in doc.raw_content
        assert "Does something useful." in doc.raw_content
        #endregion

    def test_extracts_class_docstring(self):
        #region Arrange
        source = '''"""Module."""

class MyService:
    """A service class."""

    def method(self):
        """Method docstring."""
        pass
'''
        #endregion

        #region Act
        doc = parse_docstrings("mymod.py", source)
        #endregion

        #region Assert
        assert "class MyService" in doc.raw_content
        assert "A service class." in doc.raw_content
        assert "Method docstring." in doc.raw_content
        assert doc.metadata["docstring_count"] >= 2
        #endregion

    def test_no_docstrings_returns_empty_content(self):
        #region Arrange
        source = "x = 1\n"
        #endregion

        #region Act
        doc = parse_docstrings("mymod.py", source)
        #endregion

        #region Assert
        assert doc.raw_content == ""
        assert doc.metadata["docstring_count"] == 0
        #endregion

    def test_uses_sample_python(self, sample_python_path):
        #region Arrange
        source = sample_python_path.read_text(encoding="utf-8")
        #endregion

        #region Act
        doc = parse_docstrings(str(sample_python_path), source)
        #endregion

        #region Assert
        assert "configure_app" in doc.raw_content
        assert "AuthService" in doc.raw_content
        assert "validate_token" in doc.raw_content
        #endregion
