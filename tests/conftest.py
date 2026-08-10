from __future__ import annotations

import pytest

from tutor_agent.db import Database
from tutor_agent.repositories import TutorRepository
from tutor_agent.services.tutor import TutorService


class FakeOllama:
    model = "fake-model"

    def __init__(self, reply: str = "test reply") -> None:
        self.reply = reply
        self.requests: list[list[dict[str, str]]] = []

    async def chat(self, messages: list[dict[str, str]]) -> str:
        self.requests.append(messages)
        return self.reply


@pytest.fixture
def database(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'test.db'}")
    db.create_all()
    return db


@pytest.fixture
def repository():
    return TutorRepository()


@pytest.fixture
def fake_ollama():
    return FakeOllama()


@pytest.fixture
def tutor(database, repository, fake_ollama):
    return TutorService(
        database=database,
        repository=repository,
        ollama=fake_ollama,
        history_turns=2,
    )
