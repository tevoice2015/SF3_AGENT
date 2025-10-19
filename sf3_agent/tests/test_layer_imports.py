from __future__ import annotations

import importlib
import pkgutil
import types

import pytest


def _collect_modules(package_name: str) -> list[types.ModuleType]:
    package = importlib.import_module(package_name)
    modules = [package]
    if hasattr(package, "__path__"):
        for _, name, _ in pkgutil.walk_packages(
            package.__path__, package.__name__ + "."
        ):
            modules.append(importlib.import_module(name))
    return modules


@pytest.mark.parametrize("package", ["sf3_agent.domain", "sf3_agent.policy"])
def test_layer_imports_do_not_depend_on_runtime(package: str):
    modules = _collect_modules(package)
    for module in modules:
        for value in module.__dict__.values():
            if isinstance(value, types.ModuleType) and value.__name__.startswith(
                "sf3_agent.runtime"
            ):
                pytest.fail(
                    f"{module.__name__} imports runtime module {value.__name__}"
                )
