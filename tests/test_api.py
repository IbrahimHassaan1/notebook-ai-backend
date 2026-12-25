import base64
import io

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _tiny_png_base64() -> str:
    img = Image.new("L", (40, 20), color=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "htr_model_loaded" in body
    assert "llm_configured" in body


def test_recognize_stub_mode_when_model_not_present():
    resp = client.post("/recognize", json={
        "image_base64": _tiny_png_base64(),
        "bbox": {"x": 0, "y": 0, "width": 40, "height": 20},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence"] == 0.0
    assert "not loaded" in body["raw_text"].lower()


def test_structure_endpoint_classifies_and_returns_markdown_stub():
    resp = client.post("/structure", json={
        "page": {
            "page": 1,
            "elements": [
                {
                    "type": "unknown", "raw_text": "Machine Learning",
                    "corrected_text": "Machine Learning", "confidence": 0.9,
                    "bbox": {"x": 10, "y": 10, "width": 200, "height": 40},
                },
                {
                    "type": "unknown", "raw_text": "- learns from data",
                    "corrected_text": "- learns from data", "confidence": 0.9,
                    "bbox": {"x": 10, "y": 60, "width": 250, "height": 20},
                },
            ],
        },
        "personality": "clean_notes",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert "Machine Learning" in body["markdown"]
    assert body["personality"] == "clean_notes"


def test_generate_endpoint_produces_valid_docx():
    resp = client.post("/generate", json={
        "markdown": "# Title\n\n- point one\n- point two\n",
        "title": "Test Notes",
        "output_format": "docx",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "Test_Notes.docx"

    doc_bytes = base64.b64decode(body["content_base64"])
    doc = Document(io.BytesIO(doc_bytes))
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Title" in all_text
    assert "point one" in all_text


def test_full_pipeline_structure_then_generate():
    """Simulates the Flutter app's actual call sequence: classify+structure,
    then take that markdown straight into /generate."""
    structure_resp = client.post("/structure", json={
        "page": {
            "page": 1,
            "elements": [{
                "type": "unknown", "raw_text": "Neural networks learn patterns",
                "corrected_text": "Neural networks learn patterns", "confidence": 0.92,
                "bbox": {"x": 10, "y": 10, "width": 300, "height": 20},
            }],
        },
        "personality": "clean_notes",
    })
    assert structure_resp.status_code == 200
    markdown = structure_resp.json()["markdown"]

    generate_resp = client.post("/generate", json={
        "markdown": markdown, "title": "Pipeline Test", "output_format": "docx",
    })
    assert generate_resp.status_code == 200
    assert generate_resp.json()["filename"] == "Pipeline_Test.docx"
