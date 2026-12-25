from fastapi import APIRouter

from app.schemas import GenerateRequest, GenerateResponse
from app.services import docgen_service

router = APIRouter(prefix="/generate", tags=["generate"])


@router.post("", response_model=GenerateResponse)
def generate(body: GenerateRequest) -> GenerateResponse:
    filename, content_b64 = docgen_service.generate(body.markdown, body.title, body.output_format.value)
    return GenerateResponse(filename=filename, content_base64=content_b64, output_format=body.output_format)
