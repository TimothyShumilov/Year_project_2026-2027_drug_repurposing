from typing import Annotated

from fastapi import APIRouter, Path, Query, Request

from . import service
from .auth import User, issue_token
from .database import Database
from .schemas import Credentials, PredictionInput, PredictionResult, ServiceInfo, Token

router = APIRouter()
protected = APIRouter(responses={401: {"description": "Отсутствует или недействителен JWT"}})
PredictionId = Annotated[int, Path(ge=1, le=2**31 - 1)]
record_errors = {403: {"description": "Чужой прогноз"}, 404: {"description": "Прогноз не найден"}}


@router.get("/info", summary="Описание сервиса и список мишеней")
def info(request: Request) -> ServiceInfo:
    return ServiceInfo(
        description="Прогноз pKi по SMILES молекулы и идентификатору белка UniProt.",
        model="Morgan MLP (target mixture)",
        targets=request.app.state.predictor.targets,
    )


@router.post(
    "/token", summary="Получить JWT", responses={401: {"description": "Неверные учётные данные"}}
)
def token(credentials: Credentials, request: Request) -> Token:
    return issue_token(credentials, request.app.state.settings)


@protected.post("/forward", response_model=PredictionResult, summary="Рассчитать и сохранить pKi")
def forward(data: PredictionInput, request: Request, user: User, session: Database):
    return service.predict_and_save(session, user, request.app.state.predictor, data)


@protected.get(
    "/history", response_model=list[PredictionResult], summary="История прогнозов от новых к старым"
)
def history(
    user: User,
    session: Database,
    target_id: Annotated[str | None, Query(pattern="^[A-Za-z0-9]{1,10}$")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
):
    return service.list_predictions(session, user, target_id, limit, offset)


@protected.get(
    "/history/{prediction_id}",
    response_model=PredictionResult,
    responses=record_errors,
    summary="Показать сохранённый прогноз",
)
def get_record(prediction_id: PredictionId, user: User, session: Database):
    return service.get_prediction(session, user, prediction_id)


@protected.delete(
    "/history/{prediction_id}",
    status_code=204,
    responses=record_errors,
    summary="Удалить свой прогноз",
)
def delete_record(prediction_id: PredictionId, user: User, session: Database):
    service.delete_prediction(session, user, prediction_id)


router.include_router(protected)
