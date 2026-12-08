"""config._get: an empty value never hides one set further down."""

import pytest

pytest.importorskip("pipecat")  # skipped when run from the main book-api venv

from alwaraq_voice import config  # noqa: E402


def test_empty_voice_env_falls_through_to_root_env(monkeypatch):
    monkeypatch.delenv("X_TEST_KEY", raising=False)
    monkeypatch.setattr(config, "_ENV_FILES", [{"X_TEST_KEY": ""}, {"X_TEST_KEY": "from-root"}])
    assert config._get("X_TEST_KEY") == "from-root"


def test_process_env_wins(monkeypatch):
    monkeypatch.setenv("X_TEST_KEY", "from-process")
    monkeypatch.setattr(config, "_ENV_FILES", [{"X_TEST_KEY": "from-voice"}, {"X_TEST_KEY": "from-root"}])
    assert config._get("X_TEST_KEY") == "from-process"


def test_empty_process_env_falls_through(monkeypatch):
    monkeypatch.setenv("X_TEST_KEY", "")
    monkeypatch.setattr(config, "_ENV_FILES", [{}, {"X_TEST_KEY": "from-root"}])
    assert config._get("X_TEST_KEY") == "from-root"


def test_default_when_unset(monkeypatch):
    monkeypatch.delenv("X_TEST_KEY", raising=False)
    monkeypatch.setattr(config, "_ENV_FILES", [{}, {}])
    assert config._get("X_TEST_KEY", "d") == "d"
