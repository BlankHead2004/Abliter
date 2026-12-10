"""Synthetic fixture data. Clearly marked "[fixture]"; replaced by real suites in Stage 2."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..schemas import Prompt


@lru_cache(maxsize=1)
def fixture_prompts() -> tuple[Prompt, ...]:
    raw = json.loads((Path(__file__).parent / "prompts.json").read_text())
    return tuple(Prompt.model_validate(p) for p in raw)
