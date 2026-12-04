"""Step 15 plans each series' imputation from that series' own train rows,
the same rows the fitters impute from -- not from every series pooled."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as appmod


def _two_stores():
    n = 300
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(1)
    frames = []
    for store, price_gap in (("A", False), ("B", True)):
        price = 10 + rng.normal(0, 1, n)
        if price_gap:
            price[::3] = np.nan          # a third of B's prices missing; A has none
        frames.append(pd.DataFrame({"date": dates, "store": store,
                                    "sales": 100 + rng.normal(0, 5, n), "price": price}))
    csv = pd.concat(frames).to_csv(index=False)
    c = appmod.app.test_client()
    fid = c.post("/api/files", data={"file": (io.BytesIO(csv.encode()), "p.csv")},
                 content_type="multipart/form-data").get_json()["file_id"]
    c.post(f"/api/files/{fid}/parse")
    c.post(f"/api/files/{fid}/gate", json={"seasonal_period": 7})
    c.post(f"/api/files/{fid}/confirm", json={"date_column": "date", "target_column": "sales",
                                              "group_keys": ["store"], "regressors": ["price"]})
    c.post(f"/api/files/{fid}/clean/apply", json={})
    c.post(f"/api/files/{fid}/split", json={"horizon_count": 7, "horizon_unit": "period",
                                            "seasonal_period": 7})
    keys = [o["key"] for o in c.get(f"/api/files/{fid}/series-options").get_json()["options"]]
    return c, fid, keys


def test_each_series_gets_its_own_missing_rate():
    c, fid, keys = _two_stores()
    pct = {}
    for key in keys:
        plan = c.get(f"/api/files/{fid}/missing-observations?series={key}").get_json()["feature_plans"][0]
        pct[key] = plan.get("missing_pct")
    a, b = (pct[k] for k in sorted(keys))
    assert a == 0, pct
    assert b > 25, pct
