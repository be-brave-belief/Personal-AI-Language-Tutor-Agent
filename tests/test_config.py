import pytest
from pydantic import ValidationError

from tutor_agent.config import Settings


def test_feishu_only_configured_when_enabled_and_credentials_present():
    settings = Settings(FEISHU_ENABLED=True, FEISHU_APP_ID="cli_123", FEISHU_APP_SECRET="secret")
    assert settings.feishu_is_configured is True

    disabled = Settings(FEISHU_ENABLED=False, FEISHU_APP_ID="cli_123", FEISHU_APP_SECRET="secret")
    assert disabled.feishu_is_configured is False


def test_phase_one_rejects_non_sqlite_database_url():
    with pytest.raises(ValidationError):
        Settings(DATABASE_URL="postgresql://localhost/tutor")


def test_web_search_requires_provider_configuration_to_be_ready():
    disabled = Settings(WEB_SEARCH_ENABLED=False, TAVILY_API_KEY="key")
    assert disabled.web_search_is_configured is False

    tavily = Settings(WEB_SEARCH_ENABLED=True, TAVILY_API_KEY="key")
    assert tavily.web_search_is_configured is True

    searxng = Settings(
        WEB_SEARCH_ENABLED=True,
        WEB_SEARCH_PROVIDER="searxng",
        SEARXNG_BASE_URL="http://127.0.0.1:8080",
    )
    assert searxng.web_search_is_configured is True
