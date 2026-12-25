"""Turns structured markdown (from llm_service) into a real .docx or leaves
it as .md. Per section 6: a table in the notes should become an actual Word
table, not an image of one -- this parses '| a | b |' pipe tables into real
docx table objects rather than dumping them as monospace text.

Supported subset: '#'..'###' headings, '- '/'* ' bullets, '1. ' numbered
lists, pipe tables, and plain paragraphs. Enough for the personalities in
llm_service; not a full CommonMark implementation.
"""
from __future__ import annotations

import base64
import io
import re

from docx import Document
from docx.shared import Pt

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
_BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\d+\.\s+(.*)$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _add_runs_with_bold(paragraph, text: str) -> None:
    """Splits on **bold** and adds runs accordingly; everything else plain."""
    pos = 0
    for m in _BOLD_RE.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        paragraph.add_run(m.group(1)).bold = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def _is_table_row(line: str) -> bool:
    return line.strip().startswith("|") and line.strip().endswith("|")


def _is_separator_row(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return all(re.fullmatch(r":?-+:?", c) for c in cells if c)


def _parse_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_to_docx_bytes(markdown: str, title: str = "Notes") -> bytes:
    doc = Document()
    doc.add_heading(title, level=0)

    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if _is_table_row(stripped) and i + 1 < len(lines) and _is_separator_row(lines[i + 1]):
            header = _parse_table_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and _is_table_row(lines[i].strip()):
                rows.append(_parse_table_row(lines[i].strip()))
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Light Grid Accent 1"
            for cell, text in zip(table.rows[0].cells, header):
                cell.text = text
            for row_vals in rows:
                cells = table.add_row().cells
                for cell, text in zip(cells, row_vals):
                    cell.text = text
            continue

        m = _HEADING_RE.match(stripped)
        if m:
            level = min(len(m.group(1)), 3)
            doc.add_heading(m.group(2), level=level)
            i += 1
            continue

        m = _BULLET_RE.match(stripped)
        if m:
            p = doc.add_paragraph(style="List Bullet")
            _add_runs_with_bold(p, m.group(1))
            i += 1
            continue

        m = _NUMBERED_RE.match(stripped)
        if m:
            p = doc.add_paragraph(style="List Number")
            _add_runs_with_bold(p, m.group(1))
            i += 1
            continue

        p = doc.add_paragraph()
        _add_runs_with_bold(p, stripped)
        i += 1

    for style_name in ("Normal",):
        doc.styles[style_name].font.size = Pt(11)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def generate(markdown: str, title: str, output_format: str) -> tuple[str, str]:
    """Returns (filename, base64_content)."""
    safe_title = re.sub(r"[^\w\-]+", "_", title).strip("_") or "notes"

    if output_format == "md":
        content = markdown.encode("utf-8")
        filename = f"{safe_title}.md"
    else:
        content = markdown_to_docx_bytes(markdown, title=title)
        filename = f"{safe_title}.docx"

    return filename, base64.b64encode(content).decode("ascii")
