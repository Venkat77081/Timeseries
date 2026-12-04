"""Projects: named workspaces that hold training runs, each of which can be
closed and resumed from the step it was left on.

Layout on disk, one folder per project:

    project_store/<project_id>/project.json         name, description, dates
    project_store/<project_id>/runs/<file_id>/
        run.json        what the project screen lists: file, step, dates
        <uploaded file> the run's own copy -- the temp dir dies with the server
        session.pkl     the server-side session dict, pickled
        ui.json         the browser's wizard state, so the screens come back
                        exactly as they were left

Two things this does NOT do, stated rather than hidden:

1.  A background job (fit, tune, refit) that is still running when the
    server stops is gone. Its thread lived in this process. What a finished
    job wrote into the session is kept, because the session is saved when
    a job ends; a run interrupted mid-job resumes at that screen with the
    job to start again.

2.  The pickle is only as portable as the code that wrote it. A run saved
    before a change to a class it holds may not load after it. That is
    reported on the project screen as "cannot be resumed", with the reason,
    rather than half-loading.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import runlog

PROJECT_STORE = Path(
    os.environ.get("FORECAST_PROJECT_STORE")
    or Path(__file__).resolve().parent / "project_store"
)

MAX_NAME = 80
MAX_DESCRIPTION = 500

# One lock per run: a request and a finishing job can both try to save the
# same session at once, and two writers on one pickle is a corrupt file.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(file_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(file_id, threading.Lock())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _store() -> Path:
    PROJECT_STORE.mkdir(parents=True, exist_ok=True)
    return PROJECT_STORE


def _safe_id(value: str) -> str | None:
    """Ids come from URLs; they must never become a path outside the store."""
    value = (value or "").strip()
    return value if value and value.isalnum() and len(value) <= 40 else None


def _project_dir(project_id: str) -> Path | None:
    pid = _safe_id(project_id)
    if not pid:
        return None
    path = _store() / pid
    return path if (path / "project.json").is_file() else None


def run_dir(project_id: str, file_id: str) -> Path | None:
    pdir = _project_dir(project_id)
    fid = _safe_id(file_id)
    if not pdir or not fid:
        return None
    return pdir / "runs" / fid


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    # Write-then-rename, so a crash mid-write leaves the previous file
    # rather than half of a new one.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), "utf-8")
    os.replace(tmp, path)


def clean_name(name: str, limit: int = MAX_NAME) -> str:
    return " ".join((name or "").split())[:limit]


# ------------------------------------------------------------------ projects
def list_projects() -> list[dict]:
    out = []
    for pdir in _store().iterdir():
        meta = _read_json(pdir / "project.json")
        if not isinstance(meta, dict):
            continue
        runs = list_runs(meta["id"])
        meta["run_count"] = len(runs)
        # A project is as recent as its most recently touched run.
        meta["last_activity"] = max([meta.get("updated_at") or ""]
                                    + [r.get("updated_at") or "" for r in runs])
        out.append(meta)
    out.sort(key=lambda m: m.get("last_activity") or "", reverse=True)
    return out


def name_taken(name: str, exclude_id: str | None = None) -> bool:
    low = name.lower()
    return any(p["name"].lower() == low and p["id"] != exclude_id for p in list_projects())


def create_project(name: str, description: str = "") -> dict:
    pid = uuid.uuid4().hex[:12]
    pdir = _store() / pid
    (pdir / "runs").mkdir(parents=True)
    meta = {
        "id": pid,
        "name": name,
        "description": clean_name(description, MAX_DESCRIPTION),
        "created_at": _now(),
        "updated_at": _now(),
    }
    _write_json(pdir / "project.json", meta)
    return meta


def get_project(project_id: str) -> dict | None:
    pdir = _project_dir(project_id)
    return _read_json(pdir / "project.json") if pdir else None


def update_project(project_id: str, *, name: str | None = None,
                   description: str | None = None) -> dict | None:
    pdir = _project_dir(project_id)
    if not pdir:
        return None
    meta = _read_json(pdir / "project.json")
    if name is not None:
        meta["name"] = name
    if description is not None:
        meta["description"] = clean_name(description, MAX_DESCRIPTION)
    meta["updated_at"] = _now()
    _write_json(pdir / "project.json", meta)
    return meta


def delete_project(project_id: str) -> bool:
    pdir = _project_dir(project_id)
    if not pdir:
        return False
    shutil.rmtree(pdir, ignore_errors=True)
    return True


# ---------------------------------------------------------------------- runs
def new_run_dir(project_id: str, file_id: str) -> Path | None:
    """Where an upload made inside a project is written, instead of the
    server's temp dir -- the run has to outlive the process."""
    rdir = run_dir(project_id, file_id)
    if rdir is None:
        return None
    rdir.mkdir(parents=True, exist_ok=True)
    return rdir


def register_run(project_id: str, file_id: str, filename: str, size_label: str) -> dict:
    rdir = new_run_dir(project_id, file_id)
    meta = {
        "file_id": file_id,
        "project_id": project_id,
        "filename": filename,
        "size_label": size_label,
        "created_at": _now(),
        "updated_at": _now(),
        "screen": 1,
        "step_n": 1,
        "step_label": "Upload file",
        "phase": "A · Ingest",
        "max_step_n": 1,
    }
    _write_json(rdir / "run.json", meta)
    return meta


def list_runs(project_id: str) -> list[dict]:
    pdir = _project_dir(project_id)
    if not pdir or not (pdir / "runs").is_dir():
        return []
    out = []
    for rdir in (pdir / "runs").iterdir():
        meta = _read_json(rdir / "run.json")
        if isinstance(meta, dict):
            meta["resumable"] = (rdir / "session.pkl").is_file()
            out.append(meta)
    out.sort(key=lambda m: m.get("updated_at") or "", reverse=True)
    return out


def get_run(project_id: str, file_id: str) -> dict | None:
    rdir = run_dir(project_id, file_id)
    return _read_json(rdir / "run.json") if rdir else None


def delete_run(project_id: str, file_id: str) -> bool:
    rdir = run_dir(project_id, file_id)
    if not rdir or not rdir.is_dir():
        return False
    shutil.rmtree(rdir, ignore_errors=True)
    return True


def save_ui_state(project_id: str, file_id: str, ui: dict, progress: dict) -> dict | None:
    """The browser's half of a run: its wizard state, plus the step it is
    on so the project screen can say where each run was left."""
    rdir = run_dir(project_id, file_id)
    if not rdir or not rdir.is_dir():
        return None
    _write_json(rdir / "ui.json", ui)
    meta = _read_json(rdir / "run.json") or {}
    for k in ("screen", "step_n", "step_label", "phase", "max_step_n"):
        if k in progress:
            meta[k] = progress[k]
    meta["updated_at"] = _now()
    _write_json(rdir / "run.json", meta)
    return meta


def load_ui_state(project_id: str, file_id: str) -> dict | None:
    rdir = run_dir(project_id, file_id)
    return _read_json(rdir / "ui.json") if rdir else None


# ------------------------------------------------------------ session pickle
def save_session(session: dict) -> None:
    """Pickle a run's server-side session next to its upload.

    Whole-dict first, so objects shared between keys stay shared. If
    something in it will not pickle (a lock, an open handle), the keys
    holding it are left out and named in the log rather than failing the
    save -- every other key still survives a restart."""
    ref = session.get("_project")
    if not ref:
        return
    rdir = run_dir(ref["project_id"], ref["file_id"])
    if not rdir or not rdir.is_dir():
        return
    with _lock(ref["file_id"]):
        blob = None
        for _attempt in range(3):
            try:
                blob = pickle.dumps(dict(session), protocol=pickle.HIGHEST_PROTOCOL)
                break
            except RuntimeError:
                # "dictionary changed size during iteration": a job thread
                # wrote into the session mid-save. Try again.
                continue
            except Exception:  # noqa: BLE001 - fall back to per-key below
                break
        if blob is None:
            kept, skipped = {}, []
            for key, value in list(session.items()):
                try:
                    pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                    kept[key] = value
                except Exception:  # noqa: BLE001
                    skipped.append(key)
            if skipped:
                runlog.warn("run %s: not saved (cannot pickle): %s",
                            ref["file_id"], ", ".join(skipped))
            try:
                blob = pickle.dumps(kept, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc:  # noqa: BLE001
                runlog.warn("run %s: session not saved: %s", ref["file_id"], exc)
                return
        tmp = rdir / "session.pkl.tmp"
        tmp.write_bytes(blob)
        os.replace(tmp, rdir / "session.pkl")


class _Unpickler(pickle.Unpickler):
    """Classes defined in app.py pickle as `__main__.X` when the server was
    started with `python app.py`, and as `app.X` when it was imported. Map
    either onto whichever of the two is loaded now."""

    def find_class(self, module, name):
        if module in ("__main__", "app"):
            for candidate in ("app", "__main__"):
                mod = sys.modules.get(candidate)
                if mod is not None and hasattr(mod, name):
                    return getattr(mod, name)
        return super().find_class(module, name)


def load_session(project_id: str, file_id: str) -> dict:
    """Raises with a readable reason if the run cannot be brought back."""
    rdir = run_dir(project_id, file_id)
    if not rdir or not (rdir / "session.pkl").is_file():
        raise FileNotFoundError("This run has no saved state on disk.")
    with _lock(file_id):
        session = _Unpickler(io.BytesIO((rdir / "session.pkl").read_bytes())).load()
    path = session.get("path")
    if path is not None and not Path(path).is_file():
        # Projects moved on disk: the upload sits beside the pickle.
        local = rdir / Path(path).name
        if local.is_file():
            session["path"] = local
    session["_project"] = {"project_id": project_id, "file_id": file_id}
    return session


def project_file_ids(project_id: str) -> set[str]:
    return {r["file_id"] for r in list_runs(project_id)}


# ------------------------------------------------------- background saving
# Saving on the request thread would put a pickle of every DataFrame in the
# session on the critical path of each click. Saves are queued instead and
# written by one worker; a run asked to save twice before the worker gets
# to it is written once.
_pending: dict[str, dict] = {}
_pending_guard = threading.Lock()
_wake = threading.Event()
_worker: threading.Thread | None = None


def _drain() -> None:
    while True:
        _wake.wait()
        _wake.clear()
        while True:
            with _pending_guard:
                if not _pending:
                    break
                _fid, session = _pending.popitem()
            try:
                save_session(session)
            except Exception:  # noqa: BLE001 - one bad save must not stop the worker
                runlog.get().exception("run %s: background save failed", _fid)


def schedule_save(session: dict) -> None:
    global _worker
    ref = session.get("_project") if isinstance(session, dict) else None
    if not ref:
        return
    with _pending_guard:
        _pending[ref["file_id"]] = session
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_drain, daemon=True, name="project-saver")
            _worker.start()
    _wake.set()


def flush() -> None:
    """Write everything queued, now. For shutdown and for tests."""
    while True:
        with _pending_guard:
            if not _pending:
                return
            _fid, session = _pending.popitem()
        save_session(session)


def find_run(file_id: str) -> str | None:
    """The project a run belongs to, from its file id alone -- so a browser
    still open on a run survives a server restart without being told."""
    fid = _safe_id(file_id)
    if not fid:
        return None
    for pdir in _store().iterdir():
        if (pdir / "runs" / fid / "session.pkl").is_file():
            return pdir.name
    return None
