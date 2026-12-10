"""Make the unmodified upstream OWAD code importable.

Two things are needed and both are done here, not by editing upstream:

1. ``sys.path``: upstream imports its own modules by bare name (``import AE``,
   ``from calibrator import Calibrator``, ``import myutils``), so its folders must
   be on the path.
2. A PyYAML shim: upstream's ``myutils.get_params`` calls ``yaml.load(f)`` without
   a Loader. PyYAML >= 6.0 (the version upstream itself pins) rejects that call.
   We give a loader-less ``yaml.load`` the strictest loader, ``SafeLoader``; the
   only file it ever reads is ``configs.yml`` (plain numbers and dicts).
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OWAD_DIR = Path(os.environ.get("OWAD_DIR", PROJECT_ROOT / "third_party" / "OWAD")).resolve()
UPSTREAM_COMMIT = "b05b4f5"

_upstream: SimpleNamespace | None = None


def _install_yaml_shim() -> None:
    import yaml

    if getattr(yaml.load, "_owadrepro_shim", False):
        return
    original = yaml.load

    @functools.wraps(original)
    def load(stream, Loader=None, **kwargs):  # noqa: N803 (PyYAML's own spelling)
        return original(stream, Loader=Loader or yaml.SafeLoader, **kwargs)

    load._owadrepro_shim = True
    yaml.load = load


def import_upstream() -> SimpleNamespace:
    """Import upstream OWAD once and return its modules.

    Returns a namespace with ``AE`` (autoencoder module), ``utils`` (myutils),
    ``Calibrator`` and ``ShiftHunter`` (the OWAD classes).
    """
    global _upstream
    if _upstream is not None:
        return _upstream
    if not (OWAD_DIR / "moudles" / "shifthunter.py").exists():
        raise FileNotFoundError(
            f"Upstream OWAD not found in {OWAD_DIR}. Run ./setup.sh, or set OWAD_DIR."
        )
    os.environ.setdefault("MPLBACKEND", "Agg")  # never open plot windows
    _install_yaml_shim()
    for sub in ("", "admodels", "moudles"):
        path = str(OWAD_DIR / sub)
        if path not in sys.path:
            sys.path.insert(0, path)

    import AE  # noqa: E402  (upstream module names)
    import myutils
    from calibrator import Calibrator
    from shifthunter import ShiftHunter

    AE.EvalParams["verbose_info"] = False  # silence per-epoch prints during training
    _upstream = SimpleNamespace(AE=AE, utils=myutils, Calibrator=Calibrator, ShiftHunter=ShiftHunter)
    return _upstream
