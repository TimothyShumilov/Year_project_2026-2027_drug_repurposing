from collections.abc import Sequence

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .database import Prediction
from .predictor import Predictor
from .schemas import PredictionInput


def predict_and_save(
    session: Session, owner: str, predictor: Predictor, data: PredictionInput
) -> Prediction:
    try:
        pki = predictor.predict(data.smiles, data.target_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    record = Prediction(owner=owner, **data.model_dump(), pki=round(pki, 6))
    session.add(record)
    session.commit()
    return record


def list_predictions(
    session: Session, owner: str, target_id: str | None, limit: int, offset: int
) -> Sequence[Prediction]:
    query = select(Prediction).where(Prediction.owner == owner)
    if target_id is not None:
        query = query.where(Prediction.target_id == target_id)
    return session.scalars(query.order_by(Prediction.id.desc()).limit(limit).offset(offset)).all()


def get_prediction(session: Session, owner: str, prediction_id: int) -> Prediction:
    record = session.get(Prediction, prediction_id)
    if record is None:
        raise HTTPException(404, "Прогноз не найден")
    if record.owner != owner:
        raise HTTPException(403, "Этот прогноз принадлежит другому пользователю")
    return record


def delete_prediction(session: Session, owner: str, prediction_id: int) -> None:
    session.delete(get_prediction(session, owner, prediction_id))
    session.commit()
