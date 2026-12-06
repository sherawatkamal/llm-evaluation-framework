"""Dataset loading with content hashing, so runs on different data are never compared."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import ValidationError

from evalgate.schema import Case


class DatasetError(ValueError):
    """The dataset cannot be used."""


def load_cases(path: Path) -> tuple[list[Case], str]:
    """Return the cases and a hash of their content. Formatting and order do not change it."""
    cases: list[Case] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc.strerror}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate_json(line)
            for group in (*case.expected.facts, case.expected.forbidden):
                for pattern in group:
                    re.compile(pattern)
        except (ValidationError, re.error) as exc:
            raise DatasetError(f"{path}:{number}: {exc}") from exc
        cases.append(case)
    if not cases:
        raise DatasetError(f"{path} has no cases")
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise DatasetError(f"{path} has duplicate case ids")
    canonical = "\n".join(c.model_dump_json() for c in sorted(cases, key=lambda c: c.id))
    return cases, hashlib.sha256(canonical.encode()).hexdigest()
