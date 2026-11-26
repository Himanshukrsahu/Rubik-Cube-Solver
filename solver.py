"""Solver wrapper around Kociemba's two-phase algorithm (no GUI code).

Primary backend: the `kociemba` package (pip install kociemba).
Fallback backend: the pure-Python `RubikTwoPhase` package (module `twophase`),
handy if kociemba fails to install on your system.
"""
from __future__ import annotations

import queue
import random
import threading
from typing import List, Optional

from cube_state import SOLVED, apply_moves, random_scramble

try:  # primary backend
    import kociemba as _kociemba
except ImportError:  # pragma: no cover
    _kociemba = None
    try:  # fallback backend
        import twophase.solver as _twophase
    except ImportError:
        _twophase = None


class SolverError(Exception):
    """Raised when no solution could be produced."""


def backend_name() -> str:
    if _kociemba is not None:
        return "kociemba"
    if _twophase is not None:
        return "RubikTwoPhase"
    return "none"


def solve(state: str) -> List[str]:
    """Return a list of moves (e.g. ["R", "U'", "F2"]) that solves `state`.

    An already solved cube gives an empty list. The returned solution is always
    double-checked by applying it to the cube.
    """
    if state == SOLVED:
        return []
    try:
        if _kociemba is not None:
            text = _kociemba.solve(state)
        elif _twophase is not None:
            text = _twophase.solve(state, 20, 2)
        else:
            raise SolverError(
                "No solver library found. Install one with:  pip install kociemba"
            )
    except SolverError:
        raise
    except Exception as exc:  # the libraries raise plain ValueError / similar
        raise SolverError(f"The solver rejected this cube: {exc}") from exc

    # Both libraries may append "(18f)" style move counts; keep only the moves.
    moves = [m for m in text.replace("(", " (").split() if not m.startswith("(")]
    if apply_moves(state, moves) != SOLVED:  # safety net against any bug
        raise SolverError("Internal error: the computed solution does not solve the cube.")
    return moves


def solve_async(state: str, results: "queue.Queue") -> threading.Thread:
    """Solve in a background thread so the window never freezes.

    The thread puts ("ok", moves) or ("error", message) on `results`; the GUI
    polls the queue from the main thread (Tkinter is not thread-safe).
    """
    def work() -> None:
        try:
            results.put(("ok", solve(state)))
        except SolverError as exc:
            results.put(("error", str(exc)))
        except Exception as exc:  # never let the thread die silently
            results.put(("error", f"Unexpected error: {exc}"))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def warm_up() -> None:
    """Build the solver's lookup tables in the background right after startup,
    so the first real solve is fast."""
    def work() -> None:
        try:
            _, state = random_scramble(15, random.Random(0))
            solve(state)
        except Exception:
            pass

    threading.Thread(target=work, daemon=True).start()
