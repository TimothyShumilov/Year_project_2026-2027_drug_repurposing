from datetime import datetime, timedelta, timezone
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .schemas import Credentials, Token


def unauthorized() -> HTTPException:
    return HTTPException(401, "Требуется авторизация", headers={"WWW-Authenticate": "Bearer"})


def issue_token(credentials: Credentials, settings: Settings) -> Token:
    valid_name = compare_digest(credentials.username.encode(), settings.api_username.encode())
    valid_password = compare_digest(
        credentials.password.get_secret_value().encode(),
        settings.api_password.get_secret_value().encode(),
    )
    if not (valid_name and valid_password):
        raise unauthorized()
    expires = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_ttl_minutes)
    token = jwt.encode(
        {"sub": settings.api_username, "exp": expires},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=token)


def current_user(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))],
) -> str:
    if bearer is None:
        raise unauthorized()
    settings = request.app.state.settings
    try:
        claims = jwt.decode(
            bearer.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError:
        raise unauthorized() from None
    if claims["sub"] != settings.api_username:
        raise unauthorized()
    return claims["sub"]


User = Annotated[str, Depends(current_user)]
