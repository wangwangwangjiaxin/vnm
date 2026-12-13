from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object at {p}:{line_no}")
            rows.append(obj)
    return rows


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object at {p}:{line_no}")
            yield obj


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_lines(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def write_lines(path: str | Path, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(str(line).replace("\r", " ").replace("\n", " ").strip() + "\n")


def require_equal_lengths(**named_sequences: Sequence[Any]) -> int:
    lengths = {name: len(value) for name, value in named_sequences.items()}
    if len(set(lengths.values())) != 1:
        detail = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"Line-count mismatch: {detail}")
    return next(iter(lengths.values()), 0)


def record_id(row: dict[str, Any], fallback_index: int | None = None) -> str:
    for key in ("id", "sample_id", "uid"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    lang = str(row.get("lang", "unk"))
    split = str(row.get("split", "unk"))
    index = row.get("sample_index", fallback_index)
    if index is None:
        raise ValueError("Record has no stable id or sample_index")
    return f"{lang}:{split}:{index}"
