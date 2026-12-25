from fastapi import APIRouter, Depends, Request

from app.schemas import RecognizeRequest, RecognizeResponse
from app.services.htr_service import HTRService

router = APIRouter(prefix="/recognize", tags=["recognize"])


def get_htr_service(request: Request) -> HTRService:
    return request.app.state.htr_service


@router.post("", response_model=RecognizeResponse)
def recognize(body: RecognizeRequest, htr: HTRService = Depends(get_htr_service)) -> RecognizeResponse:
    return htr.recognize(body.image_base64, body.bbox, body.invert)
