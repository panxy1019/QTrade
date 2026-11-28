"""Explicit successor verifier binding to the unchanged native portfolio engine.

The historical module and its source inventory are never patched. Execute its
audited source in a private module namespace and bind only that instance to the
new model verifier. All budget, execution-context, quote, fee and replay checks
remain the original implementation; the new model sources enter its inventory.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any

from qtrade.research import qlib_alpha158_cszscore as model
from qtrade.research import signal_portfolio as original

AUDITED_ENGINE_SHA256 = "f7efe2280910d2e531005a49b533425366286ddd7307fc3c2787aaa266a9baa9"
ORIGINAL_REFERENCE_SHA256 = "b7696381c1b857e85baa39bf4fdab3bc7a6eee8da6d17391ee76f910f8c272d1"


def _engine() -> ModuleType:
    path = Path(original.__file__).resolve()
    source = path.read_bytes()
    model.require(sha256(source).hexdigest() == AUDITED_ENGINE_SHA256,
                  "PORTFOLIO_ENGINE_REQUIRES_NEW_SOURCE_AUDIT")
    engine = ModuleType("qtrade.research._alpha158_cszscore_portfolio_engine")
    engine.__file__ = str(path)
    engine.__package__ = "qtrade.research"
    # Only the pinned local repository source above is executable here.
    exec(compile(source, str(path), "exec"), engine.__dict__)
    engine.__dict__["qlib_model"] = model
    return engine


def run_signal_portfolio(**kwargs: Any) -> dict[str, Any]:
    model.require(kwargs.get("signal_kind") == model.KIND
                  and kwargs.get("execution_context_mode") == "controlled",
                  "ONLY_EXPLICIT_CSZSCORE_CONTROLLED_MODEL_PORTFOLIO")
    reference = kwargs.get("reference_definition", {})
    model.require(reference.get("evidence_sha256") == ORIGINAL_REFERENCE_SHA256,
                  "ORIGINAL_REFERENCE_SETTINGS_REQUIRED")
    return _engine().run_signal_portfolio(**kwargs)  # type: ignore[no-any-return]


def verify_signal_portfolio(root: Path, **kwargs: Any) -> dict[str, Any]:
    return _engine().verify_signal_portfolio(root, **kwargs)  # type: ignore[no-any-return]
