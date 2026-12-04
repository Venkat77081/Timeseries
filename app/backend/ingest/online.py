"""Layer L3 — keep re-weighting a deployed ensemble as actuals arrive.

A saved ensemble (layer L2) ships fixed weights. After deployment, the
members do not stay equally good: a promotion, a new competitor or a
change in how a series is recorded can make one of them worse. This
module moves weight toward the members that have been right RECENTLY,
using the forecasts the model actually issued and the actuals that later
arrived -- nothing is refitted.

Storage, next to the saved model (append-only, so nothing is lost on a
crash and every number can be rebuilt from the logs):

    model_store/<id>/forecasts.jsonl   one line per forecast issued:
                                       {id, at, origin, dates, combined,
                                        members: {key: [...]}, weights}
    model_store/<id>/weights.jsonl     one line per weight event:
                                       start | proposed | applied | kept
    model_store/<id>/online.json       settings + which (forecast, date)
                                       points have already been scored

Update rule (Hedge / exponentiated gradient), per batch of new actuals:

    L_i   = MAE of member i on the newly matched points, divided by the
            mean over members (so eta is unit-free)
    w_i  <- w_i * exp(-eta * L_i), renormalised
    then  every weight >= floor           (a member can recover)
    and   |w_new - w_old| <= max_step     (one bad week cannot swing all)

Modes: "off" (weights stay as shipped), "propose" (the default: a new
set is computed and waits for a person to apply or keep), "auto" (applied
at once). Every event is logged either way.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODES = ("off", "propose", "auto")
DEFAULTS = {"mode": "propose", "eta": 0.5, "floor": 0.05, "max_step": 0.15}
STALE_UPLOADS = 4   # at the floor this many updates in a row -> suggest retraining


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue   # a torn last line loses one event, not the file
    return out


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


# ------------------------------------------------------------------- state
def load_settings(folder: Path) -> dict:
    p = folder / "online.json"
    stored = json.loads(p.read_text("utf-8")) if p.is_file() else {}
    return {**DEFAULTS, "scored": [], **stored}


def save_settings(folder: Path, settings: dict) -> None:
    (folder / "online.json").write_text(json.dumps(settings, indent=2), "utf-8")


def init(folder: Path, shipped_weights: dict, mode: str = DEFAULTS["mode"]) -> None:
    """Called once, when the model is saved (or lazily on first use)."""
    if (folder / "weights.jsonl").is_file():
        return
    settings = load_settings(folder)
    settings["mode"] = mode if mode in MODES else DEFAULTS["mode"]
    save_settings(folder, settings)
    _append(folder / "weights.jsonl", {"at": _now(), "event": "start",
                                       "weights": _norm(shipped_weights), "note": "weights from step 30.5"})


def events(folder: Path) -> list[dict]:
    return _read_jsonl(folder / "weights.jsonl")


def current_weights(folder: Path) -> dict | None:
    """The last weights actually in force (start or applied)."""
    w = None
    for e in events(folder):
        if e.get("event") in ("start", "applied"):
            w = e["weights"]
    return w


def pending(folder: Path) -> dict | None:
    """A proposal nobody has decided on yet, if any."""
    last = None
    for e in events(folder):
        if e.get("event") == "proposed":
            last = e
        elif e.get("event") in ("applied", "kept") and last is not None and e.get("proposal") == last.get("id"):
            last = None
    return last


# ------------------------------------------------------------- arithmetic
def _norm(w: dict) -> dict:
    tot = sum(max(0.0, float(v)) for v in w.values()) or 1.0
    return {k: max(0.0, float(v)) / tot for k, v in w.items()}


def hedge_update(weights: dict, losses: dict, eta: float, floor: float, max_step: float) -> dict:
    """One update. `losses` are member MAEs on the same new points."""
    keys = [k for k in weights if k in losses and losses[k] is not None]
    if not keys:
        return dict(weights)
    mean_loss = float(np.mean([losses[k] for k in keys])) or 1.0
    old = np.array([weights[k] for k in keys], dtype=float)
    raw = old * np.exp(-eta * np.array([losses[k] / mean_loss for k in keys], dtype=float))
    new = raw / raw.sum()
    k = len(keys)
    floor = min(float(floor), 1.0 / k)
    for _ in range(50):   # floor and step limits interact; iterate to a fixed point
        new = np.clip(new, old - max_step, old + max_step)
        new = np.maximum(new, floor)
        new = new / new.sum()
        if np.all(new >= floor - 1e-9) and np.all(np.abs(new - old) <= max_step + 1e-9):
            break
    out = dict(weights)
    out.update({key: round(float(v), 6) for key, v in zip(keys, new)})
    return _norm(out)


def score_new_actuals(folder: Path, actuals: dict[str, float]) -> tuple[dict, int, list[str]]:
    """Match issued forecasts to actuals that have arrived since.

    Returns (member MAE on the NEW points, number of new points, their
    keys). A (forecast, date) point is scored once, ever."""
    settings = load_settings(folder)
    done = set(settings.get("scored") or [])
    errs: dict[str, list[float]] = {}
    new_keys = []
    for rec in _read_jsonl(folder / "forecasts.jsonl"):
        for j, d in enumerate(rec.get("dates") or []):
            key = f"{rec['id']}|{d}"
            if key in done or d not in actuals or actuals[d] is None:
                continue
            new_keys.append(key)
            for m, vals in (rec.get("members") or {}).items():
                if j < len(vals) and vals[j] is not None:
                    errs.setdefault(m, []).append(abs(float(actuals[d]) - float(vals[j])))
    return ({m: float(np.mean(v)) for m, v in errs.items() if v}, len(new_keys), new_keys)


def step(folder: Path, actuals: dict[str, float]) -> dict | None:
    """Run one online update from an upload's actuals. Returns the event
    written (proposed or applied), or None when there was nothing new."""
    settings = load_settings(folder)
    if settings["mode"] == "off":
        return None
    weights = current_weights(folder)
    if not weights:
        return None
    losses, n, keys = score_new_actuals(folder, actuals)
    if n == 0 or not losses:
        return None
    new = hedge_update(weights, losses, settings["eta"], settings["floor"], settings["max_step"])
    biggest = max(new, key=lambda k: abs(new[k] - weights.get(k, 0.0)))
    event = {
        "id": uuid.uuid4().hex[:10], "at": _now(),
        "event": "applied" if settings["mode"] == "auto" else "proposed",
        "weights": new, "previous": weights, "losses": losses, "n_points": n,
        "note": f"{biggest.replace('::', ' · ')} {weights.get(biggest, 0):.0%} -> {new[biggest]:.0%}",
    }
    raw = hedge_update(weights, losses, settings["eta"], 0.0, 1.0)
    if abs(raw[biggest] - weights.get(biggest, 0)) > settings["max_step"] + 1e-9:
        event["note"] += f" (capped at the ±{settings['max_step']:.0%} step limit)"
    _append(folder / "weights.jsonl", event)
    settings["scored"] = sorted(set(settings.get("scored") or []) | set(keys))
    save_settings(folder, settings)
    return event


def decide(folder: Path, accept: bool) -> dict | None:
    """Apply or keep the pending proposal. Returns the event written."""
    p = pending(folder)
    if p is None:
        return None
    event = {"at": _now(), "proposal": p["id"],
             "event": "applied" if accept else "kept",
             "weights": p["weights"] if accept else current_weights(folder)}
    _append(folder / "weights.jsonl", event)
    return event


def record_issued(folder: Path, origin: str, dates: list[str], combined: list,
                  members: dict[str, list], weights: dict) -> None:
    _append(folder / "forecasts.jsonl", {
        "id": uuid.uuid4().hex[:10], "at": _now(), "origin": origin, "dates": list(dates),
        "combined": list(combined), "members": members, "weights": weights,
    })


def retrain_hint(folder: Path) -> str | None:
    """A member pinned at the floor for STALE_UPLOADS updates in a row."""
    settings = load_settings(folder)
    applied = [e["weights"] for e in events(folder) if e.get("event") in ("applied", "proposed")]
    if len(applied) < STALE_UPLOADS:
        return None
    recent = applied[-STALE_UPLOADS:]
    for k in recent[-1]:
        if all(w.get(k, 1.0) <= settings["floor"] + 1e-6 for w in recent):
            return (f"{k} has sat at the {settings['floor']:.0%} floor for {STALE_UPLOADS} updates in a row -- "
                    f"consider retraining this model (roadmap step 38).")
    return None


def summary(folder: Path) -> dict:
    settings = load_settings(folder)
    return {
        "mode": settings["mode"], "modes": list(MODES), "eta": settings["eta"],
        "floor": settings["floor"], "max_step": settings["max_step"],
        "weights": current_weights(folder), "pending": pending(folder),
        "events": [{k: v for k, v in e.items() if k != "previous"} for e in events(folder)],
        "forecasts_issued": len(_read_jsonl(folder / "forecasts.jsonl")),
        "points_scored": len(settings.get("scored") or []),
        "retrain_hint": retrain_hint(folder),
    }
