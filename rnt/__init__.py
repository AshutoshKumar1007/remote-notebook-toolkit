"""rnt — Local-first remote notebook development toolkit for Kaggle.

Public SDK entry points:

    from rnt import Rnt                 # unified facade (control plane + data-plane factory)
    from rnt import connect             # shortcut to attach a data-plane session
    from rnt import errors              # every catchable exception

Lower-level building blocks remain available (``rnt.kaggle.ControlPlane``,
``rnt.session.InteractiveSession``) for advanced use.
"""

from __future__ import annotations

import logging

__version__ = "0.4.0b1"

# Library SDK attaches NullHandler only — never alters root or host logging (OWASP / PEP 282).
logging.getLogger("rnt").addHandler(logging.NullHandler())

from rnt import errors
from rnt.client import Rnt, resolve_accelerator


def connect(url, *, project_dir=None, on_output=None, bootstrap=False):
    """Attach to a running Kaggle kernel and return an InteractiveSession.

    Reconnect executes zero setup code by default (``bootstrap=False``).
    Thin shortcut for ``InteractiveSession.connect``."""
    from rnt.session import InteractiveSession
    return InteractiveSession.connect(
        url, project_dir=project_dir, on_output=on_output, bootstrap=bootstrap)


__all__ = ["Rnt", "connect", "resolve_accelerator", "errors", "__version__"]
