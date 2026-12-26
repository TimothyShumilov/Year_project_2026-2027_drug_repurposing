from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)
    database_url: str = Field(min_length=1)


class Settings(DatabaseSettings):
    api_username: str = Field(min_length=1, max_length=100)
    api_password: SecretStr = Field(min_length=12, max_length=256)
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_ttl_minutes: int = Field(default=30, ge=1, le=1440)
