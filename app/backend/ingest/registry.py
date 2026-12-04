"""Saved models: a named, on-disk registry of exported bundles, and the
prediction path that runs one against a newly uploaded file.

Two design decisions worth stating, because both cost something:

1.  A saved model is *the bundle itself* -- the same zip step 35 hands you
    to download -- written to disk under a name the user chose. Nothing is
    re-derived at predict time and nothing lives in the wizard session, so
    a saved model survives a server restart and keeps working after the
    file it was trained from is long gone.

2.  Predicting runs the bundle's own `inference.py` in a SUBPROCESS, from
    a fresh copy unpacked into a temp directory. It would be faster to
    import the estimator and call it in-process. That would also mean the
    thing the app runs and the thing the user downloads are two different
    code paths, and only one of them gets exercised. This way, a bad
    bundle fails here, in front of the person who made it.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

MODEL_STORE = Path(
    os.environ.get("FORECAST_MODEL_STORE")
    or Path(__file__).resolve().parents[1] / "model_store"
)

# A prediction that hangs would hold a worker forever. Long enough for a
# slow SARIMA on a decade of daily rows; short enough to fail visibly.
PREDICT_TIMEOUT_S = 600

MAX_NAME = 80
_SAFE = re.compile(r"[^A-Za-z0-9._ -]+")


def _store() -> Path:
    MODEL_STORE.mkdir(parents=True, exist_ok=True)
    return MODEL_STORE


def clean_name(name: str) -> str:
    """The name is a label, not a path. Strip anything that could become
    one, collapse whitespace, and cap the length."""
    cleaned = _SAFE.sub("", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
    return cleaned[:MAX_NAME]


def name_taken(name: str, exclude_id: str | None = None) -> bool:
    key = clean_name(name).casefold()
    return any(m["name"].casefold() == key and m["id"] != exclude_id for m in list_models())


# ------------------------------------------------------------------ store
def target_aggregation(folder: Path, meta: dict) -> str | None:
    """How this model's target combines across periods -- step 7's
    duplicate-timestamp rule, which is also the right rule for rolling a
    forecast up to a coarser cadence: units are summed, a price or a rate
    is averaged. Saved into meta.json since 2026-09-28 and read back out
    of the bundle for anything saved before that, so the Forecast screen
    never has to guess which one a series is."""
    if meta.get("aggregation"):
        return str(meta["aggregation"])
    return (_bundle_schema(folder).get("aggregation") or None)


def _min_history_rows(folder: Path, meta: dict) -> int | None:
    """How much history this model must be handed before it may forecast.

    Saved in meta.json since 2026-09-24; for a model saved before that,
    read it back out of the bundle's own preprocessing.json rather than
    guessing or showing nothing. The bundle is the authority either way --
    this is the same number its inference.py enforces."""
    if meta.get("min_history_rows") is not None:
        return int(meta["min_history_rows"])
    bundle = folder / "bundle.zip"
    if not bundle.is_file():
        return None
    try:
        with zipfile.ZipFile(bundle) as zf:
            name = next((n for n in zf.namelist() if n.endswith("artifacts/preprocessing.json")), None)
            if not name:
                return None
            value = json.loads(zf.read(name).decode("utf-8")).get("min_history_rows")
    except Exception:  # noqa: BLE001 -- a damaged bundle must not break the list
        return None
    return int(value) if value is not None else None


def list_models() -> list[dict]:
    """Newest first. A directory without a readable meta.json is skipped
    rather than crashing the list -- one corrupt save must not hide the
    rest."""
    out = []
    root = _store()
    for folder in root.iterdir() if root.exists() else []:
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except Exception:
            continue
        meta["id"] = folder.name
        bundle = folder / "bundle.zip"
        meta["bundle_bytes"] = bundle.stat().st_size if bundle.is_file() else 0
        meta["bundle_present"] = bundle.is_file()
        meta["min_history_rows"] = _min_history_rows(folder, meta)
        meta["aggregation"] = target_aggregation(folder, meta)
        out.append(meta)
    out.sort(key=lambda m: m.get("created_utc") or "", reverse=True)
    return out


def get_model(model_id: str) -> dict | None:
    folder = _folder(model_id)
    if folder is None:
        return None
    try:
        meta = json.loads((folder / "meta.json").read_text("utf-8"))
    except Exception:
        return None
    meta["id"] = folder.name
    bundle = folder / "bundle.zip"
    meta["bundle_bytes"] = bundle.stat().st_size if bundle.is_file() else 0
    meta["bundle_present"] = bundle.is_file()
    meta["min_history_rows"] = _min_history_rows(folder, meta)
    meta["aggregation"] = target_aggregation(folder, meta)
    return meta


def _folder(model_id: str) -> Path | None:
    """Resolve an id to its folder, refusing anything that escapes the
    store -- the id arrives from a URL."""
    if not model_id or "/" in model_id or "\\" in model_id or model_id.startswith("."):
        return None
    folder = (_store() / model_id).resolve()
    if not str(folder).startswith(str(_store().resolve())) or not folder.is_dir():
        return None
    return folder


def bundle_path(model_id: str) -> Path | None:
    folder = _folder(model_id)
    if folder is None:
        return None
    path = folder / "bundle.zip"
    return path if path.is_file() else None


def save_model(*, name: str, bundle_filename: str, bundle_bytes: bytes, meta: dict) -> dict:
    """Write one bundle under a user-chosen name. Returns the stored meta."""
    model_id = uuid.uuid4().hex[:12]
    folder = _store() / model_id
    folder.mkdir(parents=True)
    (folder / "bundle.zip").write_bytes(bundle_bytes)
    record = dict(meta)
    record.update({
        "id": model_id,
        "name": clean_name(name),
        "bundle_filename": bundle_filename,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    (folder / "meta.json").write_text(json.dumps(record, indent=2, default=str), "utf-8")
    record["bundle_bytes"] = len(bundle_bytes)
    record["bundle_present"] = True
    return record


def rename_model(model_id: str, name: str) -> dict | None:
    folder = _folder(model_id)
    if folder is None:
        return None
    meta = get_model(model_id)
    if meta is None:
        return None
    meta["name"] = clean_name(name)
    stored = {k: v for k, v in meta.items() if k not in ("bundle_bytes", "bundle_present")}
    (folder / "meta.json").write_text(json.dumps(stored, indent=2, default=str), "utf-8")
    return meta


def delete_model(model_id: str) -> bool:
    folder = _folder(model_id)
    if folder is None:
        return False
    shutil.rmtree(folder, ignore_errors=True)
    return True


# ------------------------------------------------- the column gate
def read_columns(path: str | Path) -> list[str]:
    """Just the header of an uploaded file, in whatever format it is."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return [str(c) for c in pd.read_parquet(p).columns]
    if suffix in (".xlsx", ".xls"):
        return [str(c) for c in pd.read_excel(p, nrows=5).columns]
    if suffix in (".tsv", ".tab"):
        return [str(c) for c in pd.read_csv(p, sep="\t", nrows=5).columns]
    if suffix in (".json",):
        return [str(c) for c in pd.read_json(p).columns]
    return [str(c) for c in pd.read_csv(p, nrows=5).columns]


def count_rows(path: str | Path) -> int | None:
    """Data rows in an uploaded file, header excluded. Returns None when
    the format makes it expensive or ambiguous rather than guessing."""
    p = Path(path)
    suffix = p.suffix.lower()
    try:
        if suffix in (".csv", ".tsv", ".tab", ".txt", ""):
            # Line count, not a parse: this runs on every upload and the
            # number is only ever used to warn.
            with p.open("rb") as fh:
                lines = sum(1 for _ in fh)
            return max(0, lines - 1)
        if suffix in (".parquet", ".pq"):
            return int(len(pd.read_parquet(p)))
        if suffix in (".xlsx", ".xls"):
            return int(len(pd.read_excel(p)))
        if suffix == ".json":
            return int(len(pd.read_json(p)))
    except Exception:  # noqa: BLE001 -- a row count must never block an upload
        return None
    return None


def history_check(meta: dict, rows: int | None) -> dict:
    """Say up front how much history the model needs, and flag a file that
    looks short -- without pretending to be the authority on it.

    The bundle's own `check_history` is the authority, and it counts
    periods AFTER putting the series back on its calendar grid, so a gappy
    file can carry more periods than it has rows. Refusing here on the raw
    row count would therefore refuse files that would have run. This
    warns; the bundle decides."""
    need = meta.get("min_history_rows")
    need = int(need) if need is not None else None
    if need is None:
        return {"required": None, "rows": rows, "short": False, "message": ""}
    label = f"needs at least {need} periods of history"
    if rows is None:
        return {"required": need, "rows": None, "short": False,
                "message": f"This model {label} (its features reach back {need - 1} periods)."}
    if rows >= need:
        return {"required": need, "rows": rows, "short": False,
                "message": f"{rows} rows supplied · this model {label}."}
    return {
        "required": need, "rows": rows, "short": True,
        "message": (f"This file has {rows} rows and the model {label} -- its features reach back "
                    f"{need - 1} periods. If the dates have gaps the bundle puts them back on the "
                    f"{meta.get('frequency') or ''} calendar grid first, which can raise the count, "
                    f"so it may still run. The bundle refuses at forecast time if it is still short."),
    }


def _bundle_schema(folder: Path) -> dict:
    """The bundle's stored schema, read straight out of its own
    preprocessing.json. Nothing here is guessed from the meta record."""
    bundle = folder / "bundle.zip"
    if not bundle.is_file():
        return {}
    try:
        with zipfile.ZipFile(bundle) as zf:
            name = next((n for n in zf.namelist() if n.endswith("artifacts/preprocessing.json")), None)
            if not name:
                return {}
            return json.loads(zf.read(name).decode("utf-8")).get("schema") or {}
    except Exception:  # noqa: BLE001
        return {}


def _read_date_column(path: Path, column: str) -> pd.Series | None:
    suffix = path.suffix.lower()
    try:
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(path, columns=[column])[column]
        if suffix in (".xlsx", ".xls"):
            return pd.read_excel(path)[column]
        if suffix == ".json":
            return pd.read_json(path)[column]
        sep = "\t" if suffix in (".tsv", ".tab") else ","
        return pd.read_csv(path, sep=sep, usecols=[column])[column]
    except Exception:  # noqa: BLE001
        return None


_ISO_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")


def _median_step(values: pd.Series, dayfirst: bool):
    """Mirrors the bundle's own `read_dates`, including its ISO exemption:
    pandas 3 applies dayfirst to ISO-8601 too (`2010-02-01` -> 2 January),
    so year-first input is parsed year-first whatever order is asked for.
    A diagnosis that read the file differently from the bundle would be
    describing a file nobody is forecasting."""
    text = pd.Series(values).astype(str)
    if dayfirst and text.str.match(_ISO_DATE).all():
        dayfirst = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, dayfirst=dayfirst, errors="coerce")
    parsed = pd.Series(parsed).dropna().drop_duplicates().sort_values()
    if len(parsed) < 3:
        return None
    step = parsed.diff().dropna().median()
    return step if pd.notna(step) else None


def expected_step(frequency: str):
    """A typical step at this cadence, measured from an actual range.

    Not `today + one offset`: the anchored aliases jump to the NEXT
    anchor, so from 2024-03-04 a quarterly offset lands on 1 April and
    reports 28 days. The acceptance band built from that was 14-42 days,
    and real quarterly data steps about 91 -- so every correct quarterly
    file was refused, and the message told the user their quarterly model
    was trained on "about every 28 days".
    """
    try:
        from .modeling import FREQUENCY_TO_PANDAS_ALIAS
        alias = FREQUENCY_TO_PANDAS_ALIAS.get(frequency)
        if not alias:
            return None
        grid = pd.Series(pd.date_range("2020-01-01", periods=9, freq=alias))
        step = grid.diff().dropna().median()
        return None if pd.isna(step) else step
    except Exception:  # noqa: BLE001
        return None


def _step_label(step) -> str:
    """A cadence a person reads, not a Timedelta's repr: pandas prints
    "1 days 00:00:00", which buries the one number that matters."""
    if step is None:
        return "?"
    total = pd.Timedelta(step).total_seconds()
    if total < 3600:
        n = round(total / 60)
        return f"{n} minute{'' if n == 1 else 's'}"
    if total < 86400:
        n = round(total / 3600)
        return f"{n} hour{'' if n == 1 else 's'}"
    n = round(total / 86400)
    return f"{n} day{'' if n == 1 else 's'}"


def _fits_cadence(step, expected) -> bool:
    """The bundle's own rule: half a step of slack each way, because
    monthly data legitimately alternates 28-31 days."""
    return step is not None and expected * 0.5 <= step <= expected * 1.5


# Asks the bundle how IT reads this file's dates, rather than mirroring
# its rule here. The two must agree: a diagnosis that parses the file
# differently from the bundle is describing a file nobody is forecasting.
# Bundles exported before the ISO exemption landed still apply dayfirst to
# ISO input, and this reports what they will actually do.
_DATE_STEP_SNIPPET = """
import json, sys
import pandas as pd
import inference as inf

prep = inf._read_json("artifacts/preprocessing.json")
col = prep["schema"]["date_column"]
df = inf.read_any(sys.argv[1])
raw = df[col]

def step(parsed):
    v = pd.Series(pd.to_datetime(parsed, errors="coerce")).dropna().drop_duplicates().sort_values()
    if len(v) < 3:
        return None
    d = v.diff().dropna().median()
    return None if pd.isna(d) else d.total_seconds()

order = (prep.get("schema") or {}).get("date_field_order") or "mm/dd"
as_read = step(inf.read_dates(raw, prep))
flipped = step(pd.to_datetime(raw, dayfirst=(order != "dd/mm"), errors="coerce"))
print(json.dumps({"as_read": as_read, "flipped": flipped, "order": order}))
"""


def _bundle_date_steps(folder: Path, path: Path) -> dict | None:
    zip_path = folder / "bundle.zip"
    if not zip_path.is_file():
        return None
    work = Path(tempfile.mkdtemp(prefix="dates_"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        data_dst = work / ("input" + path.suffix.lower())
        shutil.copyfile(path, data_dst)
        proc = subprocess.run([sys.executable, "-c", _DATE_STEP_SNIPPET, data_dst.name],
                              cwd=work, capture_output=True, text=True, timeout=PREDICT_TIMEOUT_S)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def date_check(meta: dict, folder: Path, path: Path) -> dict:
    """Read the uploaded file's dates the way the bundle will, and say so
    before a forecast is run.

    This exists because of a real, quiet failure. A first-of-month series
    re-exported day-first -- `01-02-2010` for 1 February -- parses
    month-first as 2 January, so twelve monthly periods become twelve
    consecutive days. The bundle's cadence check catches it, but only at
    run time and only as "this file steps by 1 day", which blames the
    file's cadence when the file is monthly and it is the field order
    that is wrong. Here the same evidence is turned into the actual
    diagnosis: parsed one way it is daily, parsed the other it is the
    monthly series this model was trained on.

    Advisory, like the row count: the bundle remains the authority and
    refuses on its own. What this adds is knowing before you press Run,
    and knowing what to change.
    """
    frequency = str(meta.get("frequency") or "")
    column = str(meta.get("date_column") or "")
    blank = {"severity": "unknown", "message": "", "column": column}
    if not frequency or not column:
        return blank

    expected = expected_step(frequency)
    if expected is None:
        return blank

    values = _read_date_column(path, column)
    if values is None or values.empty:
        return blank

    order = str(_bundle_schema(folder).get("date_field_order") or "mm/dd")
    dayfirst = order == "dd/mm"
    # The bundle's own reading where it can be had; the local mirror only
    # when the bundle cannot answer (missing or damaged zip).
    from_bundle = _bundle_date_steps(folder, path)
    if from_bundle:
        order = str(from_bundle.get("order") or order)
        dayfirst = order == "dd/mm"
        as_read = pd.Timedelta(seconds=from_bundle["as_read"]) if from_bundle.get("as_read") else None
        flipped = pd.Timedelta(seconds=from_bundle["flipped"]) if from_bundle.get("flipped") else None
    else:
        as_read = _median_step(values, dayfirst)
        flipped = _median_step(values, not dayfirst)

    if as_read is None:
        return blank
    if _fits_cadence(as_read, expected):
        return {"severity": "ok", "column": column, "step": _step_label(as_read), "order": order,
                "message": f"Dates read as {frequency} (about every {_step_label(as_read)}), "
                           f"matching the training file."}

    # The order NOT used to read the file -- "the other way round".
    other = "mm/dd" if dayfirst else "dd/mm"
    if _fits_cadence(flipped, expected):
        return {
            "severity": "flipped", "column": column, "step": _step_label(as_read), "order": order,
            "message": (
                f"These dates are being read {order}, the way the training file read, which makes "
                f"them step by {_step_label(as_read)} — not {frequency}. Read {other} they step by "
                f"{_step_label(flipped)}, which is the {frequency} series this model was trained "
                f"on. So the file is almost certainly written {other} (a spreadsheet round-trip "
                f"does this routinely: 01-02-2010 meaning 1 February reads as 2 January). Write "
                f"this file the way the training file was written, or as ISO yyyy-mm-dd, which is "
                f"read as ISO whichever order the model was trained with. Until then the bundle "
                f"refuses rather than forecasting the wrong dates."
            ),
        }
    return {
        "severity": "mismatch", "column": column, "step": _step_label(as_read), "order": order,
        "message": (
            f"This model was trained on {frequency} data (about every {_step_label(expected)}), but "
            f"the dates in this file step by {_step_label(as_read)}. The bundle will refuse to "
            f"forecast rather than resample them."
        ),
    }


@dataclass
class ColumnCheck:
    ok: bool                      # may we forecast at all?
    exact: bool                   # is the header identical to the training header?
    missing_required: list[str]   # the model cannot run without these
    missing_other: list[str]      # trained on, not required, absent here
    extra: list[str]              # present here, not in training -- ignored
    expected: list[str]
    found: list[str]
    message: str

    def to_json(self) -> dict:
        return {
            "ok": self.ok, "exact": self.exact,
            "missing_required": self.missing_required, "missing_other": self.missing_other,
            "extra": self.extra, "expected": self.expected, "found": self.found,
            "message": self.message,
        }


def check_columns(meta: dict, found: list[str]) -> ColumnCheck:
    """Compare an uploaded header against the header the model was trained
    on. Three outcomes, not two: identical, usable-but-different, and
    unusable. Collapsing the middle one into a refusal would block the
    common and legitimate case of a file that carries an extra column."""
    expected = [str(c) for c in (meta.get("raw_columns") or [])]
    required = [str(c) for c in (meta.get("required_columns") or [])]
    found_set = set(found)
    missing_required = [c for c in required if c not in found_set]
    missing_other = [c for c in expected if c not in found_set and c not in missing_required]
    extra = [c for c in found if c not in set(expected)]
    exact = not missing_required and not missing_other and not extra

    if missing_required:
        msg = (f"Cannot predict: the model needs {_join(missing_required)}, "
               f"and the uploaded file has no such column{'s' if len(missing_required) > 1 else ''}.")
    elif exact:
        msg = f"Columns match the training file exactly ({len(found)} columns)."
    else:
        bits = []
        if missing_other:
            bits.append(f"{_join(missing_other)} missing (trained on, but the model does not read {'them' if len(missing_other) > 1 else 'it'})")
        if extra:
            bits.append(f"{_join(extra)} extra (ignored)")
        # Not str.capitalize() -- it lowercases the rest of the string, and
        # the rest of this string is column names.
        joined = "; ".join(bits)
        msg = "Every column the model reads is present. " + joined[:1].upper() + joined[1:] + "."
    return ColumnCheck(
        ok=not missing_required, exact=exact, missing_required=missing_required,
        missing_other=missing_other, extra=extra, expected=expected, found=found, message=msg,
    )


def _join(items: list[str]) -> str:
    quoted = [f"'{c}'" for c in items]
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


# ------------------------------------------------------------- predicting
HISTORY_TAIL_POINTS = 8   # default periods of history drawn before the origin
HISTORY_TAIL_MIN = 5      # fewer than this is not a series, it is a couple of dots
HISTORY_TAIL_MAX = 20     # more crowds a short forecast off its own chart


def clamp_history_points(value) -> int:
    """The chart's history length, held inside the range the control
    offers. Clamped rather than refused: this only decides how much
    context is drawn, and a number out of range is worth honouring at the
    nearest end instead of failing a forecast over it."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return HISTORY_TAIL_POINTS
    return max(HISTORY_TAIL_MIN, min(HISTORY_TAIL_MAX, n))

# Asks the bundle for the tail of the series it forecast from, using the
# bundle's OWN build_history -- the same parse, the same duplicate
# aggregation, the same calendar grid and the same stored clip bounds the
# forecast ran on. Reading the uploaded CSV here instead would plot
# something subtly different from what the model saw (raw duplicate rows,
# no grid, unclipped outliers) and label it as the model's history.
_HISTORY_TAIL_SNIPPET = """
import json, sys
import inference as inf
manifest, prep, _model = inf.load_bundle()
df = inf.read_any(sys.argv[1])
inf.validate_schema(df, prep)
dates, y, _reg, _fut = inf.build_history(df, prep)
n = int(sys.argv[2])
keep = [(d, v) for d, v in zip(dates, y) if v == v]
out = [{"date": str(d.date()), "value": round(float(v), 6)} for d, v in keep[-n:]]
print(json.dumps(out))
"""


def _history_tail(work: Path, data_name: str, points: int) -> list[dict]:
    """The last `points` observed periods, as the bundle sees them.

    Best effort on purpose: a forecast that came back must not be thrown
    away because the chart's context could not be built. An empty list
    draws the forecast on its own, which is what this screen did before.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _HISTORY_TAIL_SNIPPET, data_name, str(int(points))],
            cwd=work, capture_output=True, text=True, timeout=PREDICT_TIMEOUT_S)
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        rows = json.loads(proc.stdout.strip().splitlines()[-1])
        return rows if isinstance(rows, list) else []
    except Exception:  # noqa: BLE001
        return []


def bundle_offsets(folder: Path) -> dict | None:
    """Layer L5's per-horizon error quantiles shipped in this bundle, if the
    run had them: the ensemble's own (weights.json) or a single model's
    (preprocessing.json)."""
    bundle = folder / "bundle.zip"
    if not bundle.is_file():
        return None
    try:
        with zipfile.ZipFile(bundle) as zf:
            names = zf.namelist()
            if "artifacts/weights.json" in names:
                spec = json.loads(zf.read("artifacts/weights.json"))
                return (spec.get("intervals") or {}).get("offsets")
            if "artifacts/preprocessing.json" in names:
                prep = json.loads(zf.read("artifacts/preprocessing.json"))
                return (prep.get("intervals") or {}).get("offsets")
    except Exception:  # noqa: BLE001
        return None
    return None


def save_last_forecast(model_id: str, result: dict, mode: str) -> None:
    """Keep the most recent forecast with the model, for the Plan step
    (layer L6): planning reads what was actually forecast rather than
    forecasting again."""
    folder = _folder(model_id)
    if folder is None or not result.get("ok"):
        return
    tail = result.get("history_tail") or []
    record = {
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode, "origin": tail[-1]["date"] if tail else None,
        "rows": result.get("rows") or [], "offsets": bundle_offsets(folder),
    }
    (folder / "last_forecast.json").write_text(json.dumps(record, default=float), "utf-8")


def last_forecast(model_id: str) -> dict | None:
    folder = _folder(model_id)
    path = folder / "last_forecast.json" if folder else None
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def read_actuals(model_id: str, data_path: str | Path) -> dict[str, float]:
    """{YYYY-MM-DD: value} of the target in an uploaded file, for scoring
    forecasts issued earlier (layer L3). Dates are read the way the app
    reads them everywhere (`parse_date_series`), and duplicate dates are
    combined with the model's own step 7 rule (sum or mean)."""
    from .clean import parse_date_series

    folder = _folder(model_id)
    meta = get_model(model_id) or {}
    date_col, target_col = meta.get("date_column"), meta.get("target_column")
    if folder is None or not date_col or not target_col:
        return {}
    path = Path(data_path)
    suffix = path.suffix.lower()
    try:
        if suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path, columns=[date_col, target_col])
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(path)[[date_col, target_col]]
        elif suffix == ".json":
            df = pd.read_json(path)[[date_col, target_col]]
        else:
            df = pd.read_csv(path, sep="\t" if suffix in (".tsv", ".tab") else ",", usecols=[date_col, target_col])
    except Exception:  # noqa: BLE001
        return {}
    dates = parse_date_series(df[date_col].astype(str))
    values = pd.to_numeric(df[target_col], errors="coerce")
    frame = pd.DataFrame({"d": dates.dt.strftime("%Y-%m-%d"), "v": values}).dropna()
    how = "mean" if (target_aggregation(folder, meta) or "sum") == "mean" else "sum"
    grouped = frame.groupby("d")["v"].agg(how)
    return {d: float(v) for d, v in grouped.items()}


def run_prediction(model_id: str, data_path: str | Path, *, horizon: int | None = None,
                   mode: str = "continue", history_points: int | None = None,
                   weights: dict | None = None) -> dict:
    """Unpack the saved bundle into a scratch directory and run its own
    inference.py there, under this interpreter, as a subprocess."""
    zip_path = bundle_path(model_id)
    if zip_path is None:
        return {"ok": False, "error": "That saved model has no bundle on disk."}
    work = Path(tempfile.mkdtemp(prefix="predict_"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        data_dst = work / ("input" + Path(data_path).suffix.lower())
        shutil.copyfile(data_path, data_dst)
        out_csv = work / "forecast.csv"
        cmd = [sys.executable, "inference.py", "--data", data_dst.name,
               "--mode", mode, "--out", out_csv.name]
        if horizon:
            cmd += ["--horizon", str(int(horizon))]
        if weights:
            # Layer L3: the ensemble's current re-weighted mix, not the
            # weights it shipped with.
            (work / "weights_override.json").write_text(json.dumps(weights), "utf-8")
            cmd += ["--weights", "weights_override.json"]
        started = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True,
                                  timeout=PREDICT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"The forecast did not finish within {PREDICT_TIMEOUT_S}s.",
                    "stdout": "", "stderr": ""}
        elapsed = round(time.monotonic() - started, 2)
        stdout, stderr = proc.stdout.strip(), proc.stderr.strip()
        if proc.returncode != 0 or not out_csv.is_file():
            return {"ok": False, "error": _last_error(stderr) or "inference.py exited non-zero.",
                    "stdout": stdout, "stderr": stderr, "seconds": elapsed}
        fc = pd.read_csv(out_csv)
        return {
            "ok": True,
            "history_tail": _history_tail(work, data_dst.name, clamp_history_points(history_points)),
            "rows": [
                {"date": str(r["date"]),
                 "forecast": _num(r.get("forecast")),
                 "lower": _num(r.get("lower")),
                 "upper": _num(r.get("upper")),
                 **({q: _num(r.get(q)) for q in ("p10", "p50", "p90") if q in fc.columns})}
                for _, r in fc.iterrows()
            ],
            # An ensemble's members, each forecast on its own (layer L3
            # scores them separately once actuals arrive).
            "members": {c.split(":", 1)[1]: [_num(v) for v in fc[c]]
                        for c in fc.columns if c.startswith("member:")},
            "csv": out_csv.read_text("utf-8"),
            "summary": stdout.splitlines()[-1] if stdout else "",
            "warnings": _warnings(stderr),
            "stdout": stdout, "stderr": stderr, "seconds": elapsed,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def history_tail(model_id: str, data_path: str | Path, points: int) -> list[dict]:
    """The same tail on its own, for when only the chart's context changed.

    Re-running the forecast to redraw more history would re-estimate a
    `refit` model for no reason; this unpacks the bundle and asks it for
    the series, nothing else."""
    zip_path = bundle_path(model_id)
    if zip_path is None:
        return []
    work = Path(tempfile.mkdtemp(prefix="tail_"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        data_dst = work / ("input" + Path(data_path).suffix.lower())
        shutil.copyfile(data_path, data_dst)
        return _history_tail(work, data_dst.name, clamp_history_points(points))
    except Exception:  # noqa: BLE001
        return []
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 6)


def _warnings(stderr: str) -> list[str]:
    """inference.py speaks through warnings.warn, which python renders as
    'file:line: UserWarning: text'. Show the text."""
    out = []
    for line in stderr.splitlines():
        if "Warning:" in line:
            out.append(line.split("Warning:", 1)[1].strip())
    return out


def _last_error(stderr: str) -> str:
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    return last.split(":", 1)[1].strip() if ":" in last and "Error" in last.split(":", 1)[0] else last
