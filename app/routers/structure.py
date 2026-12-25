from fastapi import APIRouter, Depends, Request

from app.schemas import StructureRequest, StructureResponse
from app.services.classifier_service import classify_page
from app.services.llm_service import LLMService

router = APIRouter(prefix="/structure", tags=["structure"])


def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service


@router.post("", response_model=StructureResponse)
def structure(body: StructureRequest, llm: LLMService = Depends(get_llm_service)) -> StructureResponse:
    classified_elements = classify_page(body.page.elements)
    page = body.page.model_copy(update={"elements": classified_elements})
    markdown = llm.structure(page, body.personality, body.instructions)
    return StructureResponse(markdown=markdown, personality=body.personality)
