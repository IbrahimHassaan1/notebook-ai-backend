import base64
import io

from docx import Document

from app.services import docgen_service


SAMPLE_MD = """# Machine Learning

## Supervised Learning

Supervised learning uses labeled data.

- Includes classification
- Includes regression

**Examples**

| Model | Accuracy |
|---|---|
| CNN | 91% |
| ResNet | 94% |
"""


def test_generate_md_passthrough():
    filename, content_b64 = docgen_service.generate(SAMPLE_MD, "My Notes", "md")
    assert filename == "My_Notes.md"
    decoded = base64.b64decode(content_b64).decode("utf-8")
    assert decoded == SAMPLE_MD


def test_generate_docx_has_headings_bullets_and_table():
    filename, content_b64 = docgen_service.generate(SAMPLE_MD, "My Notes", "docx")
    assert filename == "My_Notes.docx"

    doc_bytes = base64.b64decode(content_b64)
    doc = Document(io.BytesIO(doc_bytes))

    heading_texts = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    assert "Machine Learning" in heading_texts
    assert "Supervised Learning" in heading_texts

    bullet_texts = [p.text for p in doc.paragraphs if p.style.name == "List Bullet"]
    assert "Includes classification" in bullet_texts
    assert "Includes regression" in bullet_texts

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert [c.text for c in table.rows[0].cells] == ["Model", "Accuracy"]
    assert [c.text for c in table.rows[1].cells] == ["CNN", "91%"]
    assert [c.text for c in table.rows[2].cells] == ["ResNet", "94%"]


def test_bold_runs_rendered():
    filename, content_b64 = docgen_service.generate(SAMPLE_MD, "My Notes", "docx")
    doc_bytes = base64.b64decode(content_b64)
    doc = Document(io.BytesIO(doc_bytes))

    bold_runs = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert "Examples" in bold_runs


def test_unsafe_title_sanitized_for_filename():
    filename, _ = docgen_service.generate("hello", "My/Weird: Title!!", "md")
    assert filename == "My_Weird_Title.md"
