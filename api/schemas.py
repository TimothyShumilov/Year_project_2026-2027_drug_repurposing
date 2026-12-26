from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class ServiceInfo(BaseModel):
    description: str
    model: str
    targets: list[str] = Field(description="Поддерживаемые идентификаторы UniProt")


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=100, examples=["student"])
    password: SecretStr = Field(min_length=1, max_length=256)


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    smiles: str = Field(min_length=1, max_length=1024, examples=["CCO"])
    target_id: str = Field(min_length=1, max_length=10, examples=["P00918"])


class PredictionResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    smiles: str
    target_id: str
    pki: float = Field(description="Прогноз −log₁₀(Ki), где Ki выражена в моль/л")
    created_at: datetime
