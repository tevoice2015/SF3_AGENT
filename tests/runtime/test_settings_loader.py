from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict

import yaml  # type: ignore[import-untyped]

try:
    from sf3_agent.runtime.settings.loader import load_settings
except ModuleNotFoundError:  # pragma: no cover
    import sys

    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.runtime.settings.loader import load_settings


def _write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_load_settings_uses_defaults_when_profile_missing() -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        _write_yaml(
            base / "defaults.yml",
            {
                "profile": "dev",
                "identity_backend": "legacy",
                "identity": {"anchor_samples_min": 6},
                "round_gate": {"luma_thr": 5},
            },
        )
        settings = load_settings(base_dir=base)
        assert settings.identity_backend == "legacy"
        assert settings.identity.anchor_samples_min == 6
        assert settings.round_gate.luma_thr == 5


def test_load_settings_prefers_local_over_profile() -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        _write_yaml(
            base / "defaults.yml",
            {
                "profile": "dev",
                "identity": {"anchor_samples_min": 6},
            },
        )
        _write_yaml(
            base / "settings.dev.yml",
            {"identity": {"anchor_samples_min": 8}},
        )
        _write_yaml(
            base / "settings.local.yml",
            {"identity": {"anchor_samples_min": 9}},
        )
        settings = load_settings(base_dir=base)
        assert settings.identity.anchor_samples_min == 9


def test_types_are_coerced_correctly() -> None:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        _write_yaml(
            base / "defaults.yml",
            {
                "profile": "dev",
                "identity": {
                    "color_part_weights": [0.6, 0.3, 0.1],
                    "strict_policy": "penalty",
                },
                "round_gate": {"first_round_hud_optional": False},
            },
        )
        settings = load_settings(base_dir=base)
        assert settings.identity.color_part_weights == (0.6, 0.3, 0.1)
        assert settings.identity.strict_policy == "penalty"
        assert settings.round_gate.first_round_hud_optional is False
