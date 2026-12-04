"""Forecast with an exported ENSEMBLE (layer L2: Combine models).

    python inference.py --data new_history.csv [--horizon N] [--mode continue|frozen|refit] [--out forecast.csv]

This bundle holds one complete, self-contained bundle per member under
`members/`, plus `artifacts/weights.json`. Each member is run exactly as it
would be on its own (its own `inference.py`, its own pinned preprocessing,
in a fresh interpreter), and the forecasts are blended:

    forecast = sum(weight_i * forecast_i),   weights >= 0, sum to 1

`lower`/`upper` are blended the same way. When the run had layer L5 on,
`p10`/`p50`/`p90` are the ensemble's OWN calibrated quantiles (from the
ensemble's validation errors), not a blend of the members' quantiles.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODES = ("continue", "frozen", "refit")


def _offset(offsets: dict, q: float, k: int) -> float:
    vals = offsets["by_horizon"][str(q)]
    return float(vals[min(max(k, 1), len(vals)) - 1])


def run_member(member_dir: Path, data: Path, mode: str, horizon: int | None, out: Path) -> pd.DataFrame:
    cmd = [sys.executable, "inference.py", "--data", str(data), "--mode", mode, "--out", str(out)]
    if horizon:
        cmd += ["--horizon", str(horizon)]
    proc = subprocess.run(cmd, cwd=member_dir, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"member {member_dir.name} failed:\n{proc.stderr}")
    return pd.read_csv(out)


def self_check(out: pd.DataFrame, mode: str) -> bool:
    ref = HERE / "tests/reference_forecast.csv"
    if not ref.exists() or mode != "frozen":
        return True
    expected = pd.read_csv(ref)["forecast"].to_numpy(dtype=float)
    got = out["forecast"].to_numpy(dtype=float)[:len(expected)]
    if len(got) != len(expected) or not np.allclose(got, expected, rtol=1e-4, atol=1e-6, equal_nan=True):
        warnings.warn("self-check FAILED: the blended forecast differs from the bundled reference.")
        return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--mode", default="continue", choices=MODES)
    ap.add_argument("--out", default="forecast.csv")
    ap.add_argument("--weights", help="JSON file {member_key: weight} overriding artifacts/weights.json "
                                      "(layer L3 re-weighting after deployment)")
    a = ap.parse_args(argv)

    spec = json.loads((HERE / "artifacts/weights.json").read_text())
    if a.weights:
        override = json.loads(Path(a.weights).read_text())
        for m in spec["members"]:
            if m["key"] in override:
                m["weight"] = float(override[m["key"]])
        tot = sum(m["weight"] for m in spec["members"]) or 1.0
        for m in spec["members"]:
            m["weight"] /= tot
    data = Path(a.data).resolve()
    frames, weights = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for m in spec["members"]:
            out = Path(tmp) / f"{m['dir']}.csv"
            frames.append(run_member(HERE / "members" / m["dir"], data, a.mode, a.horizon, out))
            weights.append(float(m["weight"]))
    n = min(len(f) for f in frames)
    w = np.asarray(weights, dtype=float)
    blend = lambda col: np.sum([wi * f[col].to_numpy(dtype=float)[:n] for wi, f in zip(w, frames)], axis=0)  # noqa: E731
    result = pd.DataFrame({"date": frames[0]["date"].iloc[:n].to_numpy(),
                           "forecast": blend("forecast"), "lower": blend("lower"), "upper": blend("upper")})
    intervals = spec.get("intervals")
    if intervals and intervals.get("offsets"):
        for q, name in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
            result[name] = result["forecast"].to_numpy() + np.array(
                [_offset(intervals["offsets"], q, k) for k in range(1, n + 1)])
    # Each member's own forecast, so a deployment can score the members
    # separately once actuals arrive (layer L3).
    for m, f in zip(spec["members"], frames):
        result[f"member:{m['key']}"] = f["forecast"].to_numpy(dtype=float)[:n]
    ok = self_check(result, a.mode) if not a.weights else True
    result.to_csv(a.out, index=False)
    print(f"mode={a.mode}  members={len(frames)}  horizon={n}  self_check={'ok' if ok else 'FAILED'}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
