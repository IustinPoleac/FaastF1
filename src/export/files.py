"""The JSON files of the website, in web/public/data."""

from __future__ import annotations

import json
import os
import re
import unicodedata

FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "web", "public", "data"))


def slugify(year: int, event: str) -> str:
    """The address of a race on the site: 2026, "São Paulo Grand Prix" -> 2026-sao-paulo."""
    text = unicodedata.normalize("NFKD", event).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\bgrand prix\b", "", text)
    return f"{year}-" + re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def write(name: str, data) -> None:
    path = os.path.join(FOLDER, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read(name: str, default):
    path = os.path.join(FOLDER, name)
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
