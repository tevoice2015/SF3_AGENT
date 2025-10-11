# sf3_agent/tests/conftest.py
# set EVAL_DATASET_DIR=C:\Users\Usuario\Documents\Programacion\sf3_agent_B\captures
# set YOLO_MODEL=C:\Users\Usuario\Documents\Programacion\YOLO\runs_v7\train19\weights\best.pt
import sys
from pathlib import Path
import os
import pytest

# Ensure project root is on sys.path for imports during tests.
ROOT = Path(__file__).resolve().parents[2]
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)


def pytest_addoption(parser):
    # Defaults seguros en Windows (raw strings) y normalizados con Path
    default_dataset = str(
        Path(r"C:\Users\Usuario\Documents\Programacion\sf3_agent_B\captures")
    )
    default_model = str(
        Path(
            r"C:\Users\Usuario\Documents\Programacion\YOLO\runs_v7\train18\weights\best.pt"
        )
    )

    parser.addoption(
        "--dataset",
        action="store",
        default=default_dataset,
        help="Carpeta con annotations.jsonl e imágenes",
    )
    parser.addoption(
        "--model", action="store", default=default_model, help="Ruta al modelo YOLO .pt"
    )
    parser.addoption(
        "--iou",
        action="store",
        type=float,
        default=0.5,
        help="IoU threshold para matching (default 0.5)",
    )
    parser.addoption(
        "--conf",
        action="store",
        type=float,
        default=0.25,
        help="Confianza mínima YOLO (default 0.25)",
    )
    parser.addoption(
        "--p1", action="store_true", default=True, help="Perspectiva P1 para el tracker"
    )


@pytest.fixture(scope="session")
def dataset_dir(pytestconfig) -> Path:
    # Prioridad: CLI --dataset > ENV EVAL_DATASET_DIR > default del addoption
    ds = pytestconfig.getoption("--dataset") or os.getenv("EVAL_DATASET_DIR")
    if not ds:
        raise AssertionError("Provee --dataset o variable de entorno EVAL_DATASET_DIR")
    # Expande variables/usuario y resuelve a Path
    ds = os.path.expandvars(os.path.expanduser(ds))
    p = Path(ds)
    assert p.exists(), f"Dataset no existe: {p}"
    ann = p / "annotations.jsonl"
    assert ann.exists(), f"No se encontró annotations.jsonl en: {p}"
    return p


@pytest.fixture(scope="session")
def yolo_model_path(pytestconfig) -> Path:
    mp = pytestconfig.getoption("--model") or os.getenv("YOLO_MODEL")
    if not mp:
        raise AssertionError("Provee --model o variable de entorno YOLO_MODEL")
    mp = os.path.expandvars(os.path.expanduser(mp))
    p = Path(mp)
    assert p.exists(), f"Modelo YOLO no existe: {p}"
    return p


@pytest.fixture(scope="session")
def eval_params(pytestconfig):
    return dict(
        iou=float(pytestconfig.getoption("--iou")),
        conf=float(pytestconfig.getoption("--conf")),
        i_am_p1=bool(pytestconfig.getoption("--p1") or os.getenv("EVAL_IAM_P1") == "1"),
    )
