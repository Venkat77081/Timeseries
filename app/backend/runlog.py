"""A runtime log, so a failed run can be diagnosed from the record instead
of from screenshots.

Everything hard about this session's debugging came from having nothing to
read: a screen frozen at "fold 4/4 · SARIMA" and a server log containing
only HTTP status lines. Which model was fitting, how long it had taken,
whether it raised, whether the response the browser could not parse held a
non-finite number -- none of it was written down anywhere.

Writes to `run.log` beside the app (override with FORECAST_RUN_LOG), capped
and rotated so it cannot fill a disk, and mirrored to stderr.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import time
from pathlib import Path

LOG_PATH = Path(os.environ.get("FORECAST_RUN_LOG")
                or Path(__file__).resolve().parent / "run.log")
MAX_BYTES = 8 * 1024 * 1024
BACKUPS = 3

_log = logging.getLogger("forecast")


def setup() -> logging.Logger:
    if _log.handlers:
        return _log
    _log.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    try:
        fh = logging.handlers.RotatingFileHandler(
            LOG_PATH, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
        fh.setFormatter(fmt)
        _log.addHandler(fh)
    except Exception:  # noqa: BLE001 - a read-only dir must not stop the app
        pass
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    _log.addHandler(sh)
    _log.propagate = False
    _log.info("=" * 70)
    _log.info("run log opened at %s", LOG_PATH)
    return _log


def get() -> logging.Logger:
    return setup()


def attach_file(logger: logging.Logger, level: int = logging.ERROR) -> None:
    """Send another logger's records at `level` and above into run.log too
    -- the file only, since that logger already prints to the terminal."""
    for h in setup().handlers:
        if isinstance(h, logging.FileHandler) and not any(
                getattr(x, "target", None) is h for x in logger.handlers):
            logger.addHandler(_LevelGate(h, level))


class _LevelGate(logging.Handler):
    """Forwards to a shared handler, but only from `level` up."""

    def __init__(self, target: logging.Handler, level: int):
        super().__init__(level)
        self.target = target

    def emit(self, record: logging.LogRecord) -> None:
        self.target.handle(record)


class Step:
    """Time one unit of work and record how it ended.

    `fold 4/4 · SARIMA` sitting on screen for forty minutes is unreadable.
    "SARIMA fold 4/4 took 51.2s" in a file is not.
    """

    def __init__(self, what: str, **fields):
        self.what = what
        self.fields = fields
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = time.time()
        get().info("START  %s%s", self.what, _suffix(self.fields))
        return self

    def __exit__(self, exc_type, exc, tb):
        el = time.time() - self.t0
        if exc is None:
            get().info("OK     %s in %.1fs%s", self.what, el, _suffix(self.fields))
        else:
            get().exception("FAILED %s after %.1fs: %s: %s%s",
                            self.what, el, exc_type.__name__, exc, _suffix(self.fields))
        return False        # never swallow


def _suffix(fields: dict) -> str:
    if not fields:
        return ""
    return "  [" + " ".join(f"{k}={v}" for k, v in fields.items()) + "]"


# A browser left open on a dead session polls a 404 every 1.5 seconds
# forever. Written out verbatim that buries the lines worth reading, so an
# identical message repeating is counted and reported once, not logged a
# thousand times.
_last: dict[str, object] = {"key": None, "count": 0, "at": 0.0}
_REPEAT_WINDOW_S = 30.0


def _emit(level: int, msg: str, args: tuple) -> None:
    log = get()
    key = f"{level}|{msg}|{args!r}"
    now = time.time()
    if key == _last["key"] and now - float(_last["at"]) < _REPEAT_WINDOW_S:
        _last["count"] = int(_last["count"]) + 1
        return
    if _last["key"] is not None and int(_last["count"]) > 0:
        log.log(int(_last["level"]), "   (last message repeated %d more times)",
                int(_last["count"]))
    _last.update({"key": key, "count": 0, "at": now, "level": level})
    log.log(level, msg, *args)


def note(msg: str, *args) -> None:
    _emit(logging.INFO, msg, args)


def warn(msg: str, *args) -> None:
    _emit(logging.WARNING, msg, args)
