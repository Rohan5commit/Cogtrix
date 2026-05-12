"""Guard that the pytest LangChain warning filter is configured.

The filter mirrors the runtime suppression in ``src/_bootstrap.py``
for an upstream gap in ``langgraph 1.1.3`` that triggers
``LangChainPendingDeprecationWarning`` at import time.  Pytest never
loads ``_bootstrap`` so the filter must live in ``pyproject.toml``'s
``[tool.pytest.ini_options].filterwarnings`` list — this test fails
CI if that entry is removed or renamed.

Remove this test (and both filters) once langgraph passes
``allowed_objects='core'`` to its ``Reviver`` constructor.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_langchain_warning_filter_configured() -> None:
    """``pyproject.toml`` must ignore the langgraph allowed_objects warning."""
    cfg = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    filters = cfg["tool"]["pytest"]["ini_options"].get("filterwarnings", [])
    assert any("allowed_objects" in entry for entry in filters), (
        "pyproject.toml [tool.pytest.ini_options].filterwarnings must include "
        "an ``ignore:The default value of `allowed_objects` will change`` "
        "entry — matching the runtime filter in src/_bootstrap.py."
    )
