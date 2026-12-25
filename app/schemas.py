"""The JSON contract between recognition, understanding, and generation.

Mirrors the element schema from the architecture doc (section 11): every
piece of a page is one Element, typed, with enough geometry for the
classifier to reason about layout without re-parsing pixels.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ElementType(str, Enum):
    heading = "heading"
    paragraph = "paragraph"
    bullet = "bullet"
    todo = "todo"
    equation_candidate = "equation_candidate"   # flagged, not solved (v1)
    diagram_candidate = "diagram_candidate"     # flagged, not solved (v1)
    table_candidate = "table_candidate"         # flagged, not solved (v1)
    unknown = "unknown"


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class RecognizeRequest(BaseModel):
    image_base64: str = Field(..., description="PNG/JPEG bytes, base64-encoded, one line or word crop")
    bbox: BoundingBox
    invert: bool = Field(False, description="True if ink is light-on-dark; HTR expects dark-on-light")


class RecognizeResponse(BaseModel):
    raw_text: str
    corrected_text: str
    confidence: float
    was_corrected: bool
    correction_source: str  # "model" | "beam" | "spellcheck" | "none"
    bbox: BoundingBox


class Element(BaseModel):
    type: ElementType
    raw_text: str
    corrected_text: str
    confidence: float
    bbox: BoundingBox
    latex: Optional[str] = None                 # populated only once math OCR exists (v2)
    nodes: Optional[list] = None                 # populated only once diagram parsing exists (v2)
    connections: Optional[list] = None


class Page(BaseModel):
    page: int
    elements: list[Element]


class Personality(str, Enum):
    clean_notes = "clean_notes"
    study_guide = "study_guide"
    lecture_report = "lecture_report"
    research_document = "research_document"
    meeting_notes = "meeting_notes"
    flashcards = "flashcards"


class StructureRequest(BaseModel):
    page: Page
    personality: Personality = Personality.clean_notes
    instructions: Optional[str] = Field(
        None, description="Optional extra user instruction, e.g. 'focus on the CNN section'")


class StructureResponse(BaseModel):
    markdown: str
    personality: Personality


class OutputFormat(str, Enum):
    docx = "docx"
    md = "md"


class GenerateRequest(BaseModel):
    markdown: str
    title: str = "Notes"
    output_format: OutputFormat = OutputFormat.docx


class GenerateResponse(BaseModel):
    filename: str
    content_base64: str
    output_format: OutputFormat
