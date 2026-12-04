"""A minimal in-process background job runner for Phase G's long-running
fits (steps 29-34: fitting several models across several rolling-origin
folds, then tuning, can take real seconds-to-minutes). Prototype-grade,
matching the rest of this app's in-memory session storage -- one process,
one job registry, no persistence across a restart.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid

import runlog


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.status = "running"  # "running" | "done" | "error"
        self.progress = {"current": 0, "total": 0, "message": "starting…"}
        # When the progress payload last actually CHANGED. A single model
        # fit can run for many minutes, and during it the poller returns
        # the same payload over and over: the screen shows a spinner and a
        # count that does not move, which reads exactly like a hung job.
        # Reported as "stuck at last step for so long, don't know the
        # status" on a run that was working normally the whole time.
        self.last_progress_at = time.time()
        self.result = None
        self.error: str | None = None
        self.started_at = time.time()
        self.finished_at: float | None = None


JOBS: dict[str, Job] = {}

# Called with (fn, args) when any job ends, done or failed. Projects use it
# to save a run the moment its job finishes, not when the next request
# happens to arrive -- the server may be stopped before then.
AFTER_JOB: list = []

# Called with (job, args) before a job's thread starts, so the app can stamp
# the job with what it was started under (see app._stamp_job).
BEFORE_JOB: list = []


def start_job(fn, *args, **kwargs) -> str:
    """Runs fn(job, progress_cb, *args, **kwargs) on a background thread.
    fn should call progress_cb(current, total, message) periodically and
    return its result; exceptions are captured onto job.error rather than
    crashing the thread silently."""
    job_id = uuid.uuid4().hex[:12]
    job = Job(job_id)
    JOBS[job_id] = job

    def progress_cb(current: int, total: int, message: str = ""):
        nxt = {"current": current, "total": total, "message": message}
        if nxt != job.progress:
            prev = job.progress
            runlog.note("job %s  %s/%s  %s  (previous step took %.1fs)",
                        job_id, current, total, message or "-",
                        time.time() - job.last_progress_at)
            job.last_progress_at = time.time()
        job.progress = nxt

    def runner():
        runlog.note("job %s started (%s)", job_id, getattr(fn, "__name__", fn))
        try:
            job.result = fn(job, progress_cb, *args, **kwargs)
            job.status = "done"
            runlog.note("job %s done in %.1fs", job_id, time.time() - job.started_at)
        except Exception as exc:  # noqa: BLE001 - report to the poller, don't crash the thread
            job.error = f"{exc}\n{traceback.format_exc()}"
            job.status = "error"
            # The traceback goes to the file too. A job that failed used to
            # leave nothing on disk: the only copy was inside the JSON the
            # browser fetched, so if that could not be read the reason was
            # simply gone.
            runlog.get().exception("job %s FAILED after %.1fs: %s",
                                   job_id, time.time() - job.started_at, exc)
        finally:
            job.finished_at = time.time()
            for hook in AFTER_JOB:
                try:
                    hook(fn, args)
                except Exception:  # noqa: BLE001 - a hook must not mask the job's own outcome
                    runlog.get().exception("job %s: after-job hook failed", job_id)

    for hook in BEFORE_JOB:
        try:
            hook(job, args)
        except Exception:  # noqa: BLE001 - never stop a job from starting
            runlog.get().exception("job %s: before-job hook failed", job_id)
    threading.Thread(target=runner, daemon=True).start()
    return job_id


def get_job(job_id: str) -> Job | None:
    return JOBS.get(job_id)


def job_status_json(job: Job) -> dict:
    now = time.time()
    out = {
        "job_id": job.id,
        "status": job.status,
        "progress": job.progress,
        # Both in seconds. `stalled_for` is how long the CURRENT step has
        # been running -- not evidence of a fault on its own, since one
        # SARIMA search is 36 model fits, but the only thing that lets a
        # screen say "still working, 12 minutes on this step" instead of
        # showing a spinner that means nothing.
        "elapsed": round(now - job.started_at, 1),
        "stalled_for": round(now - job.last_progress_at, 1),
    }
    if job.status == "done":
        out["result"] = job.result
    if job.status == "error":
        out["error"] = job.error
    return out
