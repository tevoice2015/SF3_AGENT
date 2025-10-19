# sf3_agent/tests/conftest.py
from __future__ import annotations

import os
import sys
from pathlib import Path
import pytest

# --- Resolver el root del repo para imports locales --------------------------
# Este conftest está en: <repo>/sf3_agent/tests/conftest.py
# Subimos dos niveles para llegar al root del repo.
REPO_ROOT = Path(__file__).resolve().parents[2]
repo_root_str = str(REPO_ROOT)
if repo_root_str not in sys.path:
    sys.path.insert(0, repo_root_str)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: tests that run models or take longer")


# --- Helpers -----------------------------------------------------------------
def _str2bool(s: str) -> bool:
    return s.strip().lower() in ("1", "true", "t", "yes", "y", "on")


# --- CLI options de pytest ---------------------------------------------------
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--dataset",
        action="store",
        default=None,  # sin ruta por defecto local -> CI-friendly
        help="Carpeta del dataset que contiene annotations.jsonl e imágenes. "
        "Alternativa: variable de entorno EVAL_DATASET_DIR.",
    )
    parser.addoption(
        "--model",
        action="store",
        default=None,  # sin ruta por defecto local -> CI-friendly
        help="Ruta al modelo YOLO (.pt). Alternativa: variable de entorno YOLO_MODEL.",
    )
    parser.addoption(
        "--iou",
        action="store",
        type=float,
        default=0.5,
        help="Umbral IoU para matching (default 0.5).",
    )
    parser.addoption(
        "--conf",
        action="store",
        type=float,
        default=0.25,
        help="Confianza mínima YOLO (default 0.25).",
    )
    # Nota: store_true pondría True solo si se pasa el flag; usamos default=True
    # para mantener compatibilidad con la lógica anterior y permitir override por ENV.
    parser.addoption(
        "--p1",
        action="store_true",
        default=True,
        help="Perspectiva P1 para el tracker (override por ENV EVAL_IAM_P1).",
    )


# --- Fixtures de prerequisitos (con xfail en vez de skip) --------------------
@pytest.fixture(scope="session")
def dataset_dir(pytestconfig) -> Path:
    """
    Prioridad:
      1) CLI --dataset
      2) ENV EVAL_DATASET_DIR
    Si no hay dataset o la ruta no existe, marcamos como xfailed para conservar
    la señalización xfail/xpass en el reporte (en vez de skipped).
    """
    ds = pytestconfig.getoption("--dataset") or os.getenv("EVAL_DATASET_DIR")
    if not ds:
        pytest.xfail("Sin dataset (--dataset o EVAL_DATASET_DIR); xfailed.")
    p = Path(os.path.expandvars(os.path.expanduser(ds)))
    if not p.exists():
        pytest.xfail(f"Dataset no existe: {p}; xfailed.")
    ann = p / "annotations.jsonl"
    if not ann.exists():
        pytest.xfail(f"No se encontró annotations.jsonl en: {p}; xfailed.")
    return p


@pytest.fixture(scope="session")
def yolo_model_path(pytestconfig) -> Path:
    """
    Prioridad:
      1) CLI --model
      2) ENV YOLO_MODEL
    Si no hay modelo o la ruta no existe, marcamos xfailed.
    """
    mp = pytestconfig.getoption("--model") or os.getenv("YOLO_MODEL")
    if not mp:
        pytest.xfail("Sin modelo (--model o YOLO_MODEL); xfailed.")
    p = Path(os.path.expandvars(os.path.expanduser(mp)))
    if not p.exists():
        pytest.xfail(f"Modelo YOLO no existe: {p}; xfailed.")
    return p


@pytest.fixture(scope="session")
def eval_params(pytestconfig) -> dict:
    """
    Parámetros comunes de evaluación, con override por variables de entorno.
    EVAL_IAM_P1 puede ser: 1/true/yes/on (case-insensitive) para True.
    """
    iou = float(pytestconfig.getoption("--iou"))
    conf = float(pytestconfig.getoption("--conf"))

    # bandera por CLI (default=True para compatibilidad con versión anterior)
    p1_flag = bool(pytestconfig.getoption("--p1"))

    # override por ENV si existe
    env_p1 = os.getenv("EVAL_IAM_P1")
    if env_p1 is not None:
        try:
            p1_flag = _str2bool(env_p1)
        except Exception:
            # Si env está malformado, mantenemos el valor del CLI
            pass

    return dict(
        iou=iou,
        conf=conf,
        i_am_p1=p1_flag,
    )
