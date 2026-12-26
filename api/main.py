from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import create_engine

from .config import Settings
from .predictor import Predictor
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings()
    app.state.predictor = Predictor()
    app.state.engine = create_engine(app.state.settings.database_url, pool_pre_ping=True)
    try:
        yield
    finally:
        app.state.engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Drug Repurposing · pKi",
        description="Получите JWT через POST /token и вставьте access_token в Authorize.",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app
