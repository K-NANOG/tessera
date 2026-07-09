"""Blue, dependency-free console logging for the example scripts.

Prints timestamped step lines with the tag in the tessera blue (#2E5EFF). Colour is
emitted only to a TTY and is suppressed when NO_COLOR is set, so piping to a file stays clean.
"""
from __future__ import annotations

import os
import sys
import time

_BLUE = "\033[38;2;46;94;255m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _tty() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _paint(text: str, *codes: str) -> str:
    return ("".join(codes) + text + _RESET) if _tty() else text


def make_log(tag: str):
    """Return a timestamped logger whose ``[tag HH:MM:SS]`` prefix prints in blue."""

    def _log(msg: str) -> None:
        stamp = _paint(f"[{tag} {time.strftime('%H:%M:%S')}]", _BLUE, _BOLD)
        print(f"{stamp} {msg}", flush=True)

    return _log


def head(msg: str) -> None:
    """Print a headline result line entirely in blue."""
    print(_paint(msg, _BLUE, _BOLD), flush=True)
