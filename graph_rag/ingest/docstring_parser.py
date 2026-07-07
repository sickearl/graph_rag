"""Docstring parser: extracts module/class/function docstrings from Python source."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from typing import Optional

from graph_rag.models import DocNode


def _get_docstring(node: ast.AST) -> Optional[str]:
    """Return the docstring of an AST node, or None."""
    doc = ast.get_docstring(node)
    if doc:
        return textwrap.dedent(doc).strip()
    return None


def _format_signature(node: ast.AST) -> str:
    """Return a human-readable signature for a function or class."""
    if isinstance(node, ast.FunctionDef):
        args = [a.arg for a in node.args.args]
        return f"def {node.name}({', '.join(args)})"
    if isinstance(node, ast.AsyncFunctionDef):
        args = [a.arg for a in node.args.args]
        return f"async def {node.name}({', '.join(args)})"
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    return ""


def parse_docstrings(source_path: str, source_code: str) -> DocNode:
    """Parse a Python source file and extract all docstrings as a DocNode.

    Walks the AST and collects docstrings from the module, classes,
    and functions/methods. Each docstring is paired with its signature
    and qualified name to form a structured text document.

    Args:
        source_path: Path to the .py file.
        source_code: Full Python source text.

    Returns:
        DocNode with source_type="docstring" and reconstructed content.
    """
    tree = ast.parse(source_code, filename=source_path)

    sections: list[str] = []

    module_doc = _get_docstring(tree)
    if module_doc:
        sections.append(f"# Module: {Path(source_path).stem}\n\n{module_doc}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = _get_docstring(node)
            if doc:
                signature = _format_signature(node)
                qualified_name = _qualified_name(tree, node)
                section = f"## {signature}\n\n> `{qualified_name}`\n\n{doc}"
                sections.append(section)

    content = "\n\n---\n\n".join(sections) if sections else ""

    return DocNode.create(
        source_path=source_path,
        source_type="docstring",
        content=content,
        title=Path(source_path).stem,
        metadata={
            "line_count": source_code.count("\n") + 1,
            "char_count": len(source_code),
            "docstring_count": len(sections),
        },
    )


def _qualified_name(tree: ast.Module, target: ast.AST) -> str:
    """Return the qualified name of a node (e.g., ClassName.method_name)."""
    for parent in ast.walk(tree):
        if isinstance(parent, ast.ClassDef):
            for child in ast.iter_child_nodes(parent):
                if child is target:
                    if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        return f"{parent.name}.{target.name}"
                    return f"{parent.name}.{target.name}"
    if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return target.name
    return ""
