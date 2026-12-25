"""Turns a structured Page (recognized + classified elements) into organized
markdown, per section 7's "understand the information, don't just retype
the handwriting" principle.

The LLM receives the structured element list (type + text + confidence),
never a flat OCR string -- so it can tell a heading from a bullet from a
low-confidence guess, per section 11.
"""
from __future__ import annotations

import json

from app.schemas import Page, Personality

SYSTEM_PROMPT = """You turn a student's structured handwritten notes into a \
well-organized document. You receive a JSON list of elements, each with a \
`type` (heading/paragraph/bullet/todo/equation_candidate/diagram_candidate), \
the recognized `text`, and a recognition `confidence` (0-1).

Rules:
- Preserve the actual content and meaning; do not invent facts not present \
in the notes.
- If a low-confidence element (confidence < 0.5) seems to materially change \
the meaning, keep it but you may note "[unclear in original]" rather than \
guessing.
- equation_candidate / diagram_candidate elements are recognition-limited: \
represent them plainly (e.g. as a fenced code block or a short description) \
rather than fabricating LaTeX or a diagram you cannot see.
- Output clean Markdown only: headings, bullet lists, tables where the \
notes describe tabular data. No commentary about your process."""

_PERSONALITY_INSTRUCTIONS: dict[Personality, str] = {
    Personality.clean_notes:
        "Reorganize into clean, readable notes: proper headings, tidy bullet "
        "lists. Keep it close to the original structure -- don't add new "
        "sections that weren't implied by the notes.",
    Personality.study_guide:
        "Restructure as a study guide: for each concept, produce a short "
        "definition, then examples if the notes provide them, then a "
        "one-line 'why it matters'. Group related concepts under headings.",
    Personality.lecture_report:
        "Write this up as a short report with an introduction, body "
        "sections following the notes' topics, and a brief conclusion.",
    Personality.research_document:
        "Write this as a more formal technical document: precise "
        "terminology, clearly separated sections, and a placeholder "
        "'## References' heading at the end if none were in the notes.",
    Personality.meeting_notes:
        "Restructure as meeting notes with sections: Topics Discussed, "
        "Decisions, Action Items (owner + item if named in the notes), and "
        "Open Questions. Omit a section entirely if the notes have nothing "
        "for it -- don't invent action items.",
    Personality.flashcards:
        "Produce Markdown flashcards: for each distinct concept in the "
        "notes, a '**Q:** ...' line followed by an '**A:** ...' line. One "
        "blank line between cards.",
}


def build_user_prompt(page: Page, personality: Personality, instructions: str | None) -> str:
    elements_json = json.dumps(
        [
            {"type": el.type.value, "text": el.corrected_text, "confidence": round(el.confidence, 2)}
            for el in page.elements
        ],
        indent=2,
    )
    parts = [
        f"Task: {_PERSONALITY_INSTRUCTIONS[personality]}",
        f"\nStructured notes (page {page.page}):\n{elements_json}",
    ]
    if instructions:
        parts.append(f"\nAdditional instruction from the user: {instructions}")
    return "\n".join(parts)


class LLMService:
    """Thin wrapper around the Anthropic client so it can be swapped for a
    fake in tests without touching the router."""

    def __init__(self, api_key: str, model: str):
        self._model = model
        self._client = None
        if api_key:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)

    @property
    def available(self) -> bool:
        return self._client is not None

    def structure(self, page: Page, personality: Personality, instructions: str | None = None) -> str:
        if not self.available:
            return ("_[LLM not configured -- set ANTHROPIC_API_KEY to enable /structure. "
                    "Showing raw recognized text instead.]_\n\n" +
                    "\n\n".join(el.corrected_text for el in page.elements))

        user_prompt = build_user_prompt(page, personality, instructions)
        response = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")
