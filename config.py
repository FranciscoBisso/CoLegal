"""Configuration module."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
  """Application settings.

  This class is used to store all the settings of the application.

  Attributes:
    google_api_key (SecretStr): API key for Google
    groq_api_key (SecretStr): API key for Groq
  """

  model_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
  )
  google_api_key: SecretStr
  groq_api_key: SecretStr
