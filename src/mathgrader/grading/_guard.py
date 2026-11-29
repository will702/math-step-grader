# ruff: noqa: BLE001
"""Time-budget helper for potentially slow SymPy calls.

On the main thread a ``SIGALRM`` based timer interrupts the call. On other threads
(e.g. FastAPI workers) signals are unavailable, so "heavy" calls run in a daemon helper thread
that is abandoned (``default`` returned) once the budget expires; the abandoned computation may
keep burning CPU in the background, which is why callers also keep numeric fallbacks.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class _Timeout(BaseException):
    """Raised by the alarm handler (BaseException so SymPy's ``except Exception`` can't eat it)."""


def on_main_thread() -> bool:
    return threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM")


def guarded(
    fn: Callable[..., T],
    *args: Any,
    timeout: float = 2.0,
    default: Any = None,
    heavy: bool = True,
    **kwargs: Any,
) -> Any:
    """Run ``fn`` with a time budget. Never raises; returns ``default`` on error/timeout.

    ``heavy=False`` calls off the main thread run inline without a time budget.
    """
    if not on_main_thread():
        if not heavy:
            return _safe(fn, default, *args, **kwargs)
        return _in_thread(fn, timeout, default, *args, **kwargs)

    def _handler(signum: int, frame: Any) -> None:
        raise _Timeout()

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except ValueError:  # not main thread of main interpreter
        return _in_thread(fn, timeout, default, *args, **kwargs) if heavy else _safe(
            fn, default, *args, **kwargs
        )
    prev_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return fn(*args, **kwargs)
    except _Timeout:
        return default
    except Exception:
        return default
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        if prev_timer[0] > 0:  # restore an outer timer if one was running
            signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])


def _safe(fn: Callable[..., T], default: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:
        return default


def _in_thread(fn: Callable[..., T], timeout: float, default: Any, *args: Any, **kwargs: Any) -> Any:
    box: list[Any] = []

    def run() -> None:
        box.append(_safe(fn, default, *args, **kwargs))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return box[0] if box else default
