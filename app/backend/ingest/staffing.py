"""Layer L7: staffing from a saved forecast (Erlang A, B, C and workload).

The forecast says how many contacts arrive in each period. Staffing turns
that into how many agents (or lines) each interval needs to meet a target.

Four models, any of them usable with any workload -- the workload only
sets the recommended default and the inputs that mean something for it:

* Erlang B   -- no queue: a contact that finds every server busy is lost.
                Sized for a blocking target.  (M/M/n/n)
* Erlang C   -- a queue, and nobody gives up.  Sized for a service level:
                the share answered within a time.  (M/M/n)
* Erlang A   -- a queue where people give up after an exponential patience.
                Solved exactly as a birth-death chain; the service level is
                the probability an arrival is answered within the time,
                found by transient analysis of the tagged arrival.  (M/M/n+M)
* Workload   -- deferred work (emails, tickets): no live queue, so the
                agents needed are the hours of work arriving in a response
                window divided by the hours in it and a maximum occupancy.

Conventions, stated once:
* Service level counts every offered contact: one that abandons before the
  threshold has not been answered within it.
* Loads are per server; with chat concurrency c, a server is one chat slot
  and agents = ceil(slots / c).
* Within an interval arrivals are steady (Poisson at the interval's rate).
  That is the standard staffing assumption; it is why the interval matters.
"""
from __future__ import annotations

import csv
import io
import math
from datetime import datetime, timedelta

import numpy as np

# ---------------------------------------------------------------- options
WORKLOADS = {
    "calls":  {"label": "Calls", "unit": "calls", "recommended": "A",
               "aht": 300.0, "answer_within": 20.0, "patience": 90.0, "concurrency": 1},
    "chats":  {"label": "Chats", "unit": "chats", "recommended": "A",
               "aht": 600.0, "answer_within": 60.0, "patience": 120.0, "concurrency": 3},
    "emails": {"label": "Emails / tickets", "unit": "emails", "recommended": "W",
               "aht": 240.0, "answer_within": 4 * 3600.0, "patience": 24 * 3600.0, "concurrency": 1},
    "lines":  {"label": "Phone lines", "unit": "calls", "recommended": "B",
               "aht": 240.0, "answer_within": 20.0, "patience": 60.0, "concurrency": 1},
}
MODELS = {
    "A": "Erlang A", "C": "Erlang C", "B": "Erlang B", "W": "Workload",
}
INTERVALS = (15, 30, 60, 1440)
QUANTILES = ("P50", "P80", "P90")
DEFAULTS = {
    "service_level": 0.80, "shrinkage": 0.30, "max_occupancy": 0.85,
    "workload_occupancy": 0.90, "blocking": 0.01,
    "open": "08:00", "close": "20:00", "days": [0, 1, 2, 3, 4, 5, 6],
    "interval": 30, "quantile": "P80", "split": "flat",
}
# What an unusual combination assumes. Empty = the natural fit.
FIT_NOTES = {
    "calls":  {"A": "", "C": "Assumes no caller hangs up, so it over-staffs a little.",
               "B": "Only right if there is no hold queue: a caller who finds everyone busy hears busy.",
               "W": "Ignores queueing, so it under-staffs a live phone line."},
    "chats":  {"A": "", "C": "Assumes no customer closes the chat while waiting.",
               "B": "Only right if new chats are refused when every slot is full.",
               "W": "Ignores queueing, so it under-staffs live chat."},
    "emails": {"A": "Treats the response target as a wait inside each interval; a target of hours spans many intervals, so read it as indicative.",
               "C": "Treats the response target as a wait inside each interval; a target of hours spans many intervals, so read it as indicative.",
               "B": "Rarely fits: emails are not turned away when everyone is busy.", "W": ""},
    "lines":  {"A": "Only if callers are held (an IVR or hold queue) rather than hearing busy.",
               "C": "Only if callers are held rather than hearing busy, and none hang up.",
               "B": "", "W": "Ignores blocking; Erlang B is the usual way to count lines."},
}
_Z = {"P50": 0.0, "P80": 0.8416212335729143, "P90": 1.2815515655446004}
_P90_P10_Z = 2.5631031310892007
_UPPER_LOWER_Z = 3.919927969080108
MAX_SERVERS = 5000


# ---------------------------------------------------------------- Erlang B / C
def erlang_b(n: int, a: float) -> float:
    """Blocking probability with n servers and offered load a (Erlangs).
    The recursion B(k) = a B(k-1) / (k + a B(k-1)) is stable for any n."""
    if a <= 0:
        return 0.0
    b = 1.0
    for k in range(1, int(n) + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(n: int, a: float) -> float:
    """Probability an arrival waits (M/M/n). 1 when the queue is unstable."""
    if a <= 0:
        return 0.0
    if n <= a:
        return 1.0
    b = erlang_b(n, a)
    return n * b / (n - a * (1 - b))


def erlang_c_service_level(n: int, a: float, aht: float, t: float) -> float:
    if a <= 0:
        return 1.0
    if n <= a:
        return 0.0
    return max(0.0, 1.0 - erlang_c(n, a) * math.exp(-(n - a) * t / aht))


def erlang_c_asa(n: int, a: float, aht: float) -> float:
    if a <= 0:
        return 0.0
    if n <= a:
        return math.inf
    return erlang_c(n, a) * aht / (n - a)


# ---------------------------------------------------------------- Erlang A
def erlang_a(n: int, lam: float, mu: float, theta: float, t: float) -> dict:
    """Exact M/M/n+M measures.

    lam: arrivals per second, mu: 1/handle time, theta: 1/mean patience,
    t: service-level threshold in seconds. Returns p_wait, p_abandon,
    asa (mean wait of all arrivals, s), service_level (answered within t,
    out of every arrival) and occupancy (busy servers / n)."""
    if lam <= 0:
        return {"p_wait": 0.0, "p_abandon": 0.0, "asa": 0.0, "service_level": 1.0, "occupancy": 0.0}
    if theta <= 0:
        a = lam / mu
        if n <= a:
            return {"p_wait": 1.0, "p_abandon": 0.0, "asa": math.inf, "service_level": 0.0, "occupancy": 1.0}
        return {"p_wait": erlang_c(n, a), "p_abandon": 0.0, "asa": erlang_c_asa(n, a, 1 / mu),
                "service_level": erlang_c_service_level(n, a, 1 / mu, t), "occupancy": a / n}
    # Stationary distribution, in logs so large n cannot overflow.
    logp = [0.0]
    k = 0
    while True:
        k += 1
        rate_out = k * mu if k <= n else n * mu + (k - n) * theta
        logp.append(logp[-1] + math.log(lam) - math.log(rate_out))
        if k > n and logp[-1] - max(logp) < -40:   # e^-40: nothing left to count
            break
        if k > n + 200000:
            break
    lp = np.array(logp)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    K = len(p) - 1
    states = np.arange(K + 1)
    queue = np.clip(states - n, 0, None)
    busy = np.minimum(states, n)
    p_wait = float(p[n:].sum())
    eq = float((queue * p).sum())
    p_abandon = theta * eq / lam
    # Tagged arrival (PASTA): it finds j = k - n ahead of it in the queue.
    # Ahead count j falls at rate n*mu + j*theta; at j = 0 it is served at
    # rate n*mu. It abandons at rate theta throughout. Answered within t =
    # the "served" absorption by time t.
    J = K - n  # most customers it can find ahead
    sl = float(p[:n].sum())  # answered at once
    if J >= 0:
        init = p[n:]  # j = 0..J
        down = n * mu + np.arange(J + 1) * theta  # leaves state j (to j-1 or served)
        kill = theta
        # Uniformised transient solution on states 0..J plus two absorbing states.
        q = float(down.max() + kill)
        steps_mean = q * t
        nterms = int(steps_mean + 10 * math.sqrt(steps_mean + 1) + 20)
        v = init.astype(float).copy()
        served = 0.0
        weight = math.exp(-steps_mean)
        cdf_served = 0.0
        # P(served by t) = sum_m Poisson(m; q t) * P(served within m uniformised jumps)
        logw = -steps_mean
        for m in range(nterms + 1):
            if m > 0:
                logw += math.log(steps_mean) - math.log(m)
                # one uniformised jump
                new = v * (1 - (down + kill) / q)
                new[:-1] += v[1:] * (down[1:] / q)
                served += v[0] * (down[0] / q)
                v = new
            cdf_served += math.exp(logw) * served
            if m > steps_mean and math.exp(logw) < 1e-14:
                break
        _ = weight
        sl += cdf_served
    occupancy = float((busy * p).sum()) / n if n > 0 else 1.0
    return {"p_wait": p_wait, "p_abandon": p_abandon, "asa": eq / lam,
            "service_level": min(1.0, max(0.0, sl)), "occupancy": occupancy}


# ---------------------------------------------------------------- sizing
def size_interval(model: str, volume: float, seconds: float, *, aht: float, concurrency: int = 1,
                  service_level: float = 0.8, answer_within: float = 20.0, patience: float = 0.0,
                  blocking: float = 0.01, max_occupancy: float = 0.85, window_volume: float | None = None,
                  window_seconds: float | None = None) -> dict:
    """Servers and agents one interval needs, with the measures they give.

    volume arrives over `seconds`. For the workload model, `window_volume`
    and `window_seconds` describe the response window starting here."""
    c = max(1, int(concurrency))
    lam = max(volume, 0.0) / seconds
    mu = 1.0 / aht
    a = lam / mu
    out = {"load": a, "service_level": None, "asa": None, "abandon": None, "blocking": None}
    if volume <= 0:
        return {**out, "servers": 0, "agents": 0, "occupancy": 0.0}
    if model == "W":
        wv = window_volume if window_volume is not None else volume
        ws = window_seconds if window_seconds is not None else seconds
        work = wv * aht / ws
        s = max(1, math.ceil(work / max_occupancy - 1e-9))
        return {**out, "servers": s, "agents": math.ceil(s / c), "occupancy": min(1.0, work / s)}
    if model == "B":
        s = max(1, math.floor(a))
        while erlang_b(s, a) > blocking and s < MAX_SERVERS:
            s += 1
        b = erlang_b(s, a)
        return {**out, "servers": s, "agents": math.ceil(s / c), "blocking": b,
                "occupancy": a * (1 - b) / s}
    if model == "C":
        s = max(1, math.floor(a) + 1)
        while s < MAX_SERVERS and (erlang_c_service_level(s, a, aht, answer_within) < service_level
                                   or a / s > max_occupancy):
            s += 1
        return {**out, "servers": s, "agents": math.ceil(s / c),
                "service_level": erlang_c_service_level(s, a, aht, answer_within),
                "asa": erlang_c_asa(s, a, aht), "occupancy": a / s}
    if model == "A":
        theta = 1.0 / patience if patience and patience > 0 else 0.0
        s = max(1, math.floor(a * 0.5))
        r = erlang_a(s, lam, mu, theta, answer_within)
        while s < MAX_SERVERS and (r["service_level"] < service_level or r["occupancy"] > max_occupancy):
            s += 1
            r = erlang_a(s, lam, mu, theta, answer_within)
        return {**out, "servers": s, "agents": math.ceil(s / c), "service_level": r["service_level"],
                "asa": r["asa"], "abandon": r["p_abandon"], "occupancy": r["occupancy"]}
    raise ValueError(f"unknown model {model!r}; use one of {sorted(MODELS)}")


# ---------------------------------------------------------------- forecast -> intervals
def _parse_dt(s: str) -> datetime:
    s = str(s).replace("T", " ").replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:19] if fmt.endswith("%S") else s[:16] if fmt.endswith("%M") else s[:10], fmt)
        except ValueError:
            continue
    raise ValueError(f"cannot read the forecast date {s!r}")


def _hm(s: str) -> int:
    """'08:30' -> 510 minutes. '24:00' allowed for a closing time."""
    try:
        h, m = str(s).strip().split(":")
        v = int(h) * 60 + int(m)
    except Exception:  # noqa: BLE001
        raise ValueError(f"times are HH:MM, got {s!r}") from None
    if not 0 <= v <= 1440:
        raise ValueError(f"time {s!r} is outside the day")
    return v


def forecast_quantiles(rows: list[dict], offsets: dict | None, quantile: str) -> tuple[list[float], bool, bool]:
    """Volume per forecast row at P50/P80/P90.

    With calibrated offsets (layer L5) P50 is the forecast plus its median
    offset and the spread comes from P10-P90; otherwise the spread comes
    from the model's own 95% band. Returns (values, calibrated, had_spread)."""
    if quantile not in _Z:
        raise ValueError(f"quantile must be one of {QUANTILES}")
    calibrated = bool(offsets and offsets.get("by_horizon"))
    out, had_spread = [], True
    for k, r in enumerate(rows, start=1):
        f = float(r["forecast"])
        if calibrated:
            def off(q):
                vals = offsets["by_horizon"][str(q)]
                return float(vals[min(max(k, 1), len(vals)) - 1])
            p50 = f + off(0.5)
            sd = max(0.0, (off(0.9) - off(0.1)) / _P90_P10_Z)
        else:
            p50 = f
            lo, hi = r.get("lower"), r.get("upper")
            if lo is not None and hi is not None:
                sd = max(0.0, (float(hi) - float(lo)) / _UPPER_LOWER_Z)
            else:
                sd, had_spread = 0.0, False
        out.append(max(0.0, p50 + _Z[quantile] * sd))
    return out, calibrated, had_spread


def parse_profile(text: str) -> dict:
    """An intraday profile: rows of (weekday?, time, share).

    weekday is optional (0=Mon..6=Sun or Mon/Tue/...); without it the shares
    apply to every day. Shares are normalised per day, so any scale works."""
    names = {n: i for i, n in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
    reader = csv.DictReader(io.StringIO(text))
    cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
    if "time" not in cols or "share" not in cols:
        raise ValueError("the profile needs columns time and share (and optionally weekday)")
    prof: dict = {}
    for row in reader:
        wd_raw = (row.get(cols["weekday"]) or "").strip().lower() if "weekday" in cols else ""
        wd = None if wd_raw == "" else names.get(wd_raw[:3], None) if not wd_raw.isdigit() else int(wd_raw)
        if wd_raw and wd is None:
            raise ValueError(f"weekday {wd_raw!r} is not 0-6 or Mon-Sun")
        try:
            share = float(row[cols["share"]])
        except (TypeError, ValueError):
            raise ValueError(f"share {row.get(cols['share'])!r} is not a number") from None
        prof.setdefault(wd, {})[_hm(row[cols["time"]])] = max(0.0, share)
    if not prof:
        raise ValueError("the profile has no rows")
    return prof


def to_intervals(dates: list[str], values: list[float], interval: int, *, open_min: int, close_min: int,
                 days: list[int], split: str = "flat", profile: dict | None = None) -> tuple[list[dict], dict]:
    """Forecast rows -> staffing intervals inside opening hours.

    Finer forecasts are summed up to the interval; coarser ones are split
    across the intervals they cover (only open ones), flat or by profile.
    Returns (intervals, info) where info says what was done."""
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS} minutes")
    if close_min <= open_min:
        raise ValueError("closing time must be after opening time")
    if not dates:
        raise ValueError("the forecast has no rows")
    ts = [_parse_dt(d) for d in dates]
    step = int(round((ts[1] - ts[0]).total_seconds() / 60)) if len(ts) > 1 else 1440
    if step <= 0:
        raise ValueError("forecast dates must increase")
    step = min(step, 1440)  # weekly/monthly forecasts: treat each row as a day's worth? refused below
    if len(ts) > 1 and (ts[1] - ts[0]).days >= 2:
        raise ValueError("staffing needs a daily or finer forecast; this one is coarser than a day")
    open_len = close_min - open_min
    days = set(days)
    buckets: dict = {}
    outside = 0.0

    def add(start: datetime, vol: float):
        key = start
        buckets[key] = buckets.get(key, 0.0) + vol

    def is_open(t: datetime, length: int) -> bool:
        mins = t.hour * 60 + t.minute
        return t.weekday() in days and mins >= open_min and mins + length <= close_min

    for t, v in zip(ts, values):
        if interval == 1440:
            # daily staffing: everything inside opening hours of that day
            if step >= 1440:
                (add(datetime(t.year, t.month, t.day), v) if t.weekday() in days else None)
                if t.weekday() not in days:
                    outside += v
            else:
                if is_open(t, step):
                    add(datetime(t.year, t.month, t.day), v)
                else:
                    outside += v
            continue
        if step <= interval:
            # sum finer rows into the interval that holds them
            mins = t.hour * 60 + t.minute
            start = datetime(t.year, t.month, t.day) + timedelta(minutes=(mins // interval) * interval)
            if is_open(start, interval):
                add(start, v)
            else:
                outside += v
        else:
            # split a coarser row across the open intervals it covers
            row_start = t if step < 1440 else datetime(t.year, t.month, t.day)
            subs = []
            for j in range(step // interval):
                s = row_start + timedelta(minutes=j * interval)
                if is_open(s, interval):
                    subs.append(s)
            if not subs:
                outside += v
                continue
            if split == "profile" and profile:
                day_prof = profile.get(row_start.weekday()) or profile.get(None) or {}
                w = [day_prof.get(s.hour * 60 + s.minute, 0.0) for s in subs]
                if sum(w) <= 0:
                    w = [1.0] * len(subs)
            else:
                w = [1.0] * len(subs)
            tot = sum(w)
            for s, wi in zip(subs, w):
                add(s, v * wi / tot)
    out = []
    for start in sorted(buckets):
        length = open_len if interval == 1440 else interval
        begin = start + timedelta(minutes=open_min) if interval == 1440 else start
        out.append({"start": begin.strftime("%Y-%m-%d %H:%M"),
                    "end": (begin + timedelta(minutes=length)).strftime("%Y-%m-%d %H:%M"),
                    "seconds": length * 60, "volume": buckets[start]})
    info = {"forecast_step_minutes": step, "volume_outside_hours": outside,
            "how": ("summed" if step < interval else "split " + ("by profile" if split == "profile" and profile else "flat")
                    if step > interval else "as forecast")}
    return out, info


# ---------------------------------------------------------------- plan
def staffing_plan(rows: list[dict], offsets: dict | None, *, workload: str, model: str = "auto",
                  interval: int = 30, quantile: str = "P80", settings: dict | None = None,
                  open_time: str = "08:00", close_time: str = "20:00", days: list[int] | None = None,
                  split: str = "flat", profile_csv: str | None = None) -> dict:
    if workload not in WORKLOADS:
        raise ValueError(f"workload must be one of {sorted(WORKLOADS)}")
    wl = WORKLOADS[workload]
    m = wl["recommended"] if model in (None, "", "auto") else model
    if m not in MODELS:
        raise ValueError(f"model must be auto or one of {sorted(MODELS)}")
    s = {**DEFAULTS, **{k: wl[k] for k in ("aht", "answer_within", "patience", "concurrency")}, **(settings or {})}
    for k in ("aht", "answer_within", "patience", "concurrency", "service_level", "shrinkage",
              "max_occupancy", "workload_occupancy", "blocking"):
        try:
            s[k] = float(s[k])
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be a number") from None
    if s["aht"] <= 0:
        raise ValueError("handle time must be above zero")
    if not 0 < s["service_level"] < 1:
        raise ValueError("service level target must be above 0% and below 100% (e.g. 80%)")
    if not 0 <= s["shrinkage"] < 1:
        raise ValueError("shrinkage must be from 0% up to (not including) 100%")
    if not 0 < s["max_occupancy"] <= 1 or not 0 < s["workload_occupancy"] <= 1:
        raise ValueError("occupancy must be above 0% and at most 100%")
    if not 0 < s["blocking"] < 1:
        raise ValueError("blocking target must be above 0% and below 100% (e.g. 1%)")
    if s["concurrency"] < 1:
        raise ValueError("concurrency must be at least 1")
    profile = parse_profile(profile_csv) if (split == "profile" and profile_csv) else None
    if split == "profile" and not profile:
        raise ValueError("upload a profile CSV, or choose the flat split")
    vals, calibrated, had_spread = forecast_quantiles(rows, offsets, quantile)
    ivs, info = to_intervals([r["date"] for r in rows], vals, int(interval), open_min=_hm(open_time),
                             close_min=_hm(close_time), days=days if days is not None else DEFAULTS["days"],
                             split=split, profile=profile)
    if not ivs:
        raise ValueError("no forecast volume falls inside the opening hours")
    out = []
    window = max(s["answer_within"], 0) if m == "W" else None
    for i, iv in enumerate(ivs):
        kw = dict(aht=s["aht"], concurrency=int(s["concurrency"]), service_level=s["service_level"],
                  answer_within=s["answer_within"], patience=s["patience"] if m == "A" else 0.0,
                  blocking=s["blocking"],
                  max_occupancy=s["workload_occupancy"] if m == "W" else s["max_occupancy"])
        if m == "W":
            # the response window that starts here: volume arriving within it
            # must be cleared within it (clipped at the end of the day's hours)
            span, wv, j = 0.0, 0.0, i
            day = iv["start"][:10]
            while j < len(ivs) and ivs[j]["start"][:10] == day and span < max(window, iv["seconds"]):
                wv += ivs[j]["volume"]
                span += ivs[j]["seconds"]
                j += 1
            kw.update(window_volume=wv, window_seconds=span)
        r = size_interval(m, iv["volume"], iv["seconds"], **kw)
        lines = workload == "lines"
        scheduled = r["agents"] if lines else math.ceil(r["agents"] / (1 - s["shrinkage"]) - 1e-9)
        out.append({**iv, **{k: r[k] for k in ("agents", "servers", "service_level", "asa", "abandon",
                                                 "blocking", "occupancy", "load")},
                    "scheduled": scheduled})
    hours = sum(r["agents"] * r["seconds"] / 3600 for r in out)
    vol = sum(r["volume"] for r in out)

    def wavg(key):
        pts = [(r[key], r["volume"]) for r in out if r[key] is not None and math.isfinite(r[key])]
        tot = sum(w for _, w in pts)
        return sum(v * w for v, w in pts) / tot if tot > 0 else None
    peak = max(out, key=lambda r: r["agents"])
    notes = []
    if FIT_NOTES[workload][m]:
        notes.append(FIT_NOTES[workload][m])
    if not had_spread and quantile != "P50":
        notes.append(f"This forecast has no spread to take {quantile} from, so {quantile} equals P50.")
    if info["volume_outside_hours"] > 0.5:
        notes.append(f"{info['volume_outside_hours']:.0f} {wl['unit']} fall outside the opening hours and are not staffed.")
    if not calibrated and quantile != "P50" and had_spread:
        notes.append(f"{quantile} comes from the model's own band, not a calibrated one (switch on L5 for that).")
    return {
        "workload": workload, "model": m, "model_label": MODELS[m], "recommended": wl["recommended"],
        "interval": int(interval), "quantile": quantile, "calibrated": calibrated,
        "settings": s, "open": open_time, "close": close_time, "split_info": info,
        "intervals": out, "notes": notes, "fit_note": FIT_NOTES[workload][m],
        "summary": {"peak_agents": peak["agents"], "peak_at": peak["start"], "peak_scheduled": peak["scheduled"],
                    "agent_hours": hours, "volume": vol, "service_level": wavg("service_level"),
                    "abandon": wavg("abandon"), "asa": wavg("asa"), "occupancy": wavg("occupancy"),
                    "max_blocking": max((r["blocking"] for r in out if r["blocking"] is not None), default=None)},
    }


def plan_csv(plan: dict) -> str:
    head = ["start", "end", "volume", "agents", "scheduled", "service_level", "avg_wait_s",
            "abandon", "blocking", "occupancy"]
    lines = [",".join(head)]
    f = lambda v, d: "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"  # noqa: E731
    for r in plan["intervals"]:
        lines.append(",".join([r["start"], r["end"], f(r["volume"], 2), str(r["agents"]), str(r["scheduled"]),
                               f(r["service_level"], 4), f(r["asa"], 1), f(r["abandon"], 4),
                               f(r["blocking"], 4), f(r["occupancy"], 4)]))
    return "\n".join(lines) + "\n"
