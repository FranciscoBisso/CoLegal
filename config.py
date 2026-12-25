"""Configuration module."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
  """Credentials for supported language-model providers.

  Both credentials are optional at load time. The selected provider's key is
  validated when ``select_llm`` is called, so configuring one provider is enough.

  Attributes:
    google_api_key (``SecretStr | None``): API key for Google. Defaults to ``None``.
    groq_api_key (``SecretStr | None``): API key for Groq. Defaults to ``None``.
  """

  model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

  google_api_key: SecretStr | None = None
  groq_api_key: SecretStr | None = None

  def require_google_api_key(self) -> str:
    """Return the Google API key or raise a configuration error.

    Returns:
      The Google API key as a plain string.

    Raises:
      ValueError: If the Google API key is missing or empty.
    """
    if self.google_api_key is None or not self.google_api_key.get_secret_value().strip():
      err = "Falta `GOOGLE_API_KEY`. Configurá esa variable en el archivo `.env`."
      raise ValueError(err)
    return self.google_api_key.get_secret_value()

  def require_groq_api_key(self) -> str:
    """Return the Groq API key or raise a configuration error.

    Returns:
      The Groq API key as a plain string.

    Raises:
      ValueError: If the Groq API key is missing or empty.
    """
    if self.groq_api_key is None or not self.groq_api_key.get_secret_value().strip():
      err = "Falta `GROQ_API_KEY`. Configurá esa variable en el archivo `.env`."
      raise ValueError(err)
    return self.groq_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_llm_settings() -> LLMSettings:
  """Return cached LLM settings."""
  return LLMSettings()
