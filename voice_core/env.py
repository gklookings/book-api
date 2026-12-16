"""
Settings read from the environment, then from .env files.

Each value is the first NON-EMPTY one found, so an empty line such as
`OPENAI_API_KEY=` in one file never hides a value set further down. Several
names can be given for one setting: the first non-empty wins, which lets a
product fall back to another product's setting (e.g. a shared ICE server list).
"""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values


class EnvReader:
    def __init__(self, *env_files: Path):
        self.files: list[Mapping[str, str | None]] = [dotenv_values(p) for p in env_files]

    def get(self, *names: str, default: str = "") -> str:
        for name in names:
            value = os.environ.get(name)
            if value:
                return value
            for values in self.files:
                if values.get(name):
                    return values[name]
        return default

    def int(self, *names: str, default: int) -> int:
        return int(self.get(*names, default=str(default)))

    def float(self, *names: str, default: float) -> float:
        return float(self.get(*names, default=str(default)))
