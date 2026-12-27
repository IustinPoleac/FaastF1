"""Shared by all tests: the project folder on the path, no internet, and two real races to work with."""

import json
import shutil
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
SITE_DATA = ROOT / "web" / "public" / "data"
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """A test that needs the internet passes today and fails tomorrow. This computer itself stays reachable."""
    connect = socket.socket.connect

    def guarded(self, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"tests are offline, but something wanted {address[0]}")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture
def race_cache(tmp_path, monkeypatch) -> Path:
    """The downloaded laps of a dry race (Austria 2026) and a wet one (Bahrain 2026), in a folder of their own."""
    from src.data import cache

    folder = tmp_path / "parquet"
    folder.mkdir()
    for file in FIXTURES.glob("*.parquet"):
        shutil.copy(file, folder)
    monkeypatch.setattr(cache, "RACE_DIR", str(folder))
    return folder


def published(slug: str, part: str = "") -> dict:
    """A race as the website shows it."""
    return json.loads((SITE_DATA / "races" / f"{slug}{part}.json").read_text(encoding="utf-8"))
