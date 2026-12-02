"""Entry point for the 10xGraph API server (`10xgraph dev` / `10xgraph api`).

The server puts its own install folder first on sys.path, and that folder holds a package
named `src`, so a plain `import src` would load the server's package instead of this
project's. Putting the project root first (and src/__init__.py making ours a regular
package) makes `src` resolve to this project before the agent module is imported.
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if sys.path[0] != ROOT:
    sys.path.insert(0, ROOT)

from src.agent_txg import app  # noqa: E402

__all__ = ["app"]
