import pathlib
import re


def test_no_role_hints_in_detectors():
    backends_dir = (
        pathlib.Path(__file__).resolve().parents[1]
        / "sf3_agent"
        / "runtime"
        / "detector"
        / "backends"
    )
    patterns = [
        re.compile(r'"\s*p1\s*"'),
        re.compile(r"'\s*p1\s*'"),
        re.compile(r'"\s*p2\s*"'),
        re.compile(r"'\s*p2\s*'"),
        re.compile(r"\.sort\([^)]*key=.*x"),
        re.compile(r"\border(ed)?\b[^#\n]*\bx\b"),
    ]

    bad: list[str] = []
    for path in backends_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in patterns):
                bad.append(f"{path}:{idx}:{line.strip()}")

    assert not bad, (
        "Detector must not hint roles (p1/p2) nor rely on x-order heuristics:\n"
        + "\n".join(bad)
    )
