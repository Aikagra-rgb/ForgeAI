"""Root entrypoint for Streamlit Community Cloud (auto-detected by share.streamlit.io)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Callable

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _compute_pkg_signature(pkg_dir: Path) -> tuple[tuple[str, int], ...]:
    """Return a sorted (filename, mtime_ns) signature for Python modules inside pkg_dir."""
    if not pkg_dir.exists() or not pkg_dir.is_dir():
        return ()
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in pkg_dir.glob("*.py")))


def _ensure_fresh_forgeai_modules(
    pkg_dir: Path,
    pkg_name: str = "forgeai",
    clear_cache_fn: Callable[[], None] | None = None,
) -> bool:
    """Reload pkg_name submodules and clear cached resources only when source mtimes change."""
    current_sig = _compute_pkg_signature(pkg_dir)
    loaded_pkg = sys.modules.get(pkg_name)
    loaded_sig = getattr(loaded_pkg, "_loaded_src_sig", None) if loaded_pkg is not None else None
    if loaded_pkg is not None and loaded_sig == current_sig:
        return False

    reloaded = False
    if loaded_pkg is not None and loaded_sig is not None and loaded_sig != current_sig:
        prefix = f"{pkg_name}."
        for mod_name in list(sys.modules):
            if mod_name == pkg_name or mod_name.startswith(prefix):
                sys.modules.pop(mod_name, None)
        if clear_cache_fn is not None:
            clear_cache_fn()
        else:
            try:
                import streamlit as st

                st.cache_resource.clear()
            except Exception:
                pass
        reloaded = True

    mod = importlib.import_module(pkg_name)
    mod._loaded_src_sig = current_sig  # type: ignore[attr-defined]
    return reloaded


if __name__ == "__main__":
    _ensure_fresh_forgeai_modules(_SRC / "forgeai")
    from forgeai.app import main

    main()
