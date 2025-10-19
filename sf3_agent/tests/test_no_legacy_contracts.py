import pathlib
import re


def test_no_legacy_contracts_imports():
    root = pathlib.Path(__file__).resolve().parents[1]
    bad = []
    pattern = re.compile(r"^\s*(from|import)\s+sf3_agent(\.domain)?\.contracts\b")
    for p in root.rglob("*.py"):
        if any(part.startswith(".venv") or part == "__pycache__" for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                bad.append(f"{p}:{i}:{line.strip()}")
    assert not bad, "Legacy imports found:\n" + "\n".join(bad)
