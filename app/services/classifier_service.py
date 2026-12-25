"""Classifies recognized lines into heading / paragraph / bullet / todo /
*_candidate, using layout geometry only -- no trained model.

Why heuristic, not ML: a real classifier needs labeled examples of what
counts as a heading vs. a diagram on *your* users' pages, and you don't
have that data yet. This module is intentionally the weakest link in the
pipeline, and intentionally isolated -- swap `classify_line()` for a model
call later without touching recognition or generation. Section 14 of the
design doc's "corrections become training data" loop is exactly how you'd
collect that data: every time a user re-tags a block in the app, log
`(features, corrected_type)` somewhere and that's your training set.

Equations/diagrams/tables are FLAGGED, not solved -- each needs its own
specialized model (see README). Flagging them lets the UI show "tap to
edit manually" instead of silently mangling the content.
"""
from __future__ import annotations

import re

from app.schemas import BoundingBox, Element, ElementType

_BULLET_RE = re.compile(r"^\s*[-*•‣▪]\s+")
_TODO_RE = re.compile(r"^\s*(TODO|to-do|to do)\b[:\s]*", re.IGNORECASE)
_MATH_CHARS = set("=+-±×÷∑∫√≈≤≥∞^_" + "".join(chr(c) for c in range(0x2200, 0x22FF)))


def _body_baseline_height(bboxes: list[BoundingBox]) -> float:
    """Estimated height of ordinary body text on the page, used as the
    reference for "is this line unusually tall".

    Median is skewed with only a couple of lines on the page (e.g. one
    heading + one paragraph pulls the median toward the midpoint of both,
    so neither looks unusual relative to it). The smallest line height on
    the page is a more robust proxy for "ordinary body text" -- headings
    are reliably *larger* than the smallest text, whereas the median isn't
    reliably close to either. Not perfect (a single noisy small line can
    drag this down), but safer than the median for short pages.
    """
    heights = [b.height for b in bboxes if b.height > 0]
    return min(heights) if heights else 1.0


def _math_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    hits = sum(1 for ch in text if ch in _MATH_CHARS)
    return hits / len(text)


def classify_line(text: str, bbox: BoundingBox, median_line_height: float,
                   page_left_margin: float, min_indent_for_bullet: float = 8.0) -> ElementType:
    """Classify a single recognized line given its bbox and page context.

    `median_line_height` / `page_left_margin` should be computed once per
    page (see `classify_page`) and passed to every line on that page, so
    "is this bigger than normal" and "is this indented" are relative to the
    actual page, not a hard-coded constant.
    """
    stripped = text.strip()
    if not stripped:
        return ElementType.unknown

    if _TODO_RE.match(stripped):
        return ElementType.todo

    if _BULLET_RE.match(stripped) or (bbox.x - page_left_margin) > min_indent_for_bullet:
        return ElementType.bullet

    # A short, unusually tall line near the left margin reads as a heading.
    # ("Short" matters: a tall-but-long line is more likely just big/messy
    # handwriting, not an intentional heading.)
    if bbox.height > 1.3 * median_line_height and len(stripped) <= 60:
        return ElementType.heading

    if _math_char_ratio(stripped) > 0.15:
        return ElementType.equation_candidate

    # Very wide-and-short relative to text length, OR contains almost no
    # recognizable words -- more likely a sketch/diagram than a sentence.
    # (This is a coarse proxy; see module docstring.)
    words = stripped.split()
    if len(words) <= 2 and bbox.width > 4 * bbox.height:
        return ElementType.diagram_candidate

    return ElementType.paragraph


def classify_page(elements: list[Element]) -> list[Element]:
    """Assigns `.type` on every element in place-ish (returns new list),
    using page-wide stats (median line height, left margin) as context."""
    if not elements:
        return []

    body_h = _body_baseline_height([e.bbox for e in elements])
    left_margin = min(e.bbox.x for e in elements)

    classified = []
    for el in elements:
        el_type = classify_line(el.corrected_text, el.bbox, body_h, left_margin)
        classified.append(el.model_copy(update={"type": el_type}))
    return classified
