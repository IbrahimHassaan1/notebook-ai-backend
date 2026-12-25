import json

from app.schemas import BoundingBox, Element, ElementType, Page, Personality
from app.services.llm_service import LLMService, build_user_prompt


def _page():
    el = Element(
        type=ElementType.heading, raw_text="Machine Learning", corrected_text="Machine Learning",
        confidence=0.95, bbox=BoundingBox(x=10, y=10, width=200, height=30))
    return Page(page=1, elements=[el])


def test_build_user_prompt_includes_task_and_elements():
    prompt = build_user_prompt(_page(), Personality.study_guide, instructions=None)
    assert "study guide" in prompt.lower()
    assert "Machine Learning" in prompt
    assert "heading" in prompt


def test_build_user_prompt_includes_extra_instructions_when_given():
    prompt = build_user_prompt(_page(), Personality.clean_notes, instructions="focus on CNNs")
    assert "focus on CNNs" in prompt


def test_stub_mode_without_api_key_returns_raw_text_not_crash():
    service = LLMService(api_key="", model="claude-sonnet-4-6")
    assert service.available is False
    result = service.structure(_page(), Personality.clean_notes)
    assert "Machine Learning" in result
    assert "not configured" in result.lower()


def test_all_personalities_have_instructions():
    from app.services.llm_service import _PERSONALITY_INSTRUCTIONS
    for p in Personality:
        assert p in _PERSONALITY_INSTRUCTIONS
        assert len(_PERSONALITY_INSTRUCTIONS[p]) > 10
