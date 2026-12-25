from app.schemas import BoundingBox, Element, ElementType
from app.services.classifier_service import classify_page


def make_el(text, x, y, w, h):
    return Element(
        type=ElementType.unknown, raw_text=text, corrected_text=text, confidence=0.9,
        bbox=BoundingBox(x=x, y=y, width=w, height=h))


def test_heading_detected_by_height_and_shortness():
    elements = [
        make_el("Machine Learning", x=10, y=10, w=200, h=40),   # tall, short -> heading
        make_el("Supervised learning uses labeled data to train models", x=10, y=60, w=500, h=20),
    ]
    result = classify_page(elements)
    assert result[0].type == ElementType.heading
    assert result[1].type == ElementType.paragraph


def test_bullet_detected_by_marker():
    elements = [
        make_el("Advantages:", x=10, y=10, w=150, h=22),
        make_el("- learns from labeled data", x=10, y=40, w=300, h=20),
        make_el("- prediction", x=10, y=70, w=200, h=20),
    ]
    result = classify_page(elements)
    assert result[1].type == ElementType.bullet
    assert result[2].type == ElementType.bullet


def test_bullet_detected_by_indentation():
    elements = [
        make_el("Classification examples", x=10, y=10, w=250, h=20),
        make_el("spam or not spam", x=40, y=40, w=200, h=20),  # indented, no marker
    ]
    result = classify_page(elements)
    assert result[1].type == ElementType.bullet


def test_todo_detected():
    elements = [make_el("TODO: study neural networks", x=10, y=10, w=300, h=20)]
    result = classify_page(elements)
    assert result[0].type == ElementType.todo


def test_equation_candidate_flagged():
    elements = [
        make_el("y = x^2 + 3x - 5", x=10, y=10, w=200, h=20),
    ]
    result = classify_page(elements)
    assert result[0].type == ElementType.equation_candidate


def test_diagram_candidate_flagged_for_short_wide_sparse_text():
    elements = [
        make_el("Input NN", x=10, y=10, w=400, h=20),  # 2 words, very wide vs height
    ]
    result = classify_page(elements)
    assert result[0].type == ElementType.diagram_candidate


def test_empty_page_returns_empty():
    assert classify_page([]) == []
