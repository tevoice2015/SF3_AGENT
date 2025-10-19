import pathlib
import re


def test_no_legacy_tracking_types():
    root = pathlib.Path(__file__).resolve().parents[1]
    bad = []
    patt = re.compile(r"^\s*(from|import)\s+sf3_agent\.runtime\..*TrackingSnapshot\b")
    for path in root.rglob("*.py"):
        if any(seg.startswith(".venv") or seg == "__pycache__" for seg in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), start=1):
            if patt.search(line):
                bad.append(f"{path}:{idx}:{line.strip()}")
    assert not bad, "Legacy TrackingSnapshot imports found:\n" + "\n".join(bad)
