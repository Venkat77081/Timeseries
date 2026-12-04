"""Non-finite numbers must not make a whole response unreadable.

Python's JSON encoder writes `NaN`, `Infinity` and `-Infinity` unquoted.
That is not valid JSON and the browser's `JSON.parse` rejects it, so ONE
non-finite metric anywhere in a payload made the entire response
unparseable to the client -- the run went invisible the moment a
degenerate fold produced `MASE = inf` or `sMAPE = NaN`.

Reported as: a clean file trains fine, a file carrying -999 sentinels and
extreme outliers dies at the last step with "the server replied without a
readable body".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _strict(text: str):
    """Parse the way a browser does: bare NaN/Infinity are a hard error."""
    def boom(const):
        raise ValueError(f"bare {const} is not valid JSON")
    return json.loads(text, parse_constant=boom)


@pytest.fixture(scope="module")
def emit():
    import flask
    from app import app

    def _emit(payload):
        with app.app_context():
            return flask.jsonify(payload).get_data(as_text=True)
    return _emit


def test_a_nan_metric_does_not_break_the_whole_response(emit):
    body = emit({"mase": float("nan"), "mae": 12.5})
    parsed = _strict(body)               # would raise before the fix
    assert parsed == {"mase": None, "mae": 12.5}


def test_infinities_become_null(emit):
    parsed = _strict(emit({"skill": float("inf"), "bias": float("-inf")}))
    assert parsed == {"skill": None, "bias": None}


def test_numpy_floats_are_covered(emit):
    parsed = _strict(emit({"a": np.float64("nan"), "b": np.float32("inf"),
                           "c": np.float64(2.5)}))
    assert parsed["a"] is None and parsed["b"] is None
    assert parsed["c"] == 2.5


def test_nested_rows_are_cleaned(emit):
    payload = {"rows": [{"model": "SARIMA", "mase": float("inf")},
                        {"model": "ETS", "mase": 0.81}]}
    parsed = _strict(emit(payload))
    assert parsed["rows"][0]["mase"] is None
    assert parsed["rows"][1]["mase"] == 0.81


def test_ordinary_values_are_untouched(emit):
    payload = {"n": 3, "s": "text", "f": 1.25, "b": True, "none": None,
               "list": [1, 2.5, "x"]}
    assert _strict(emit(payload)) == payload


def test_a_numpy_bool_is_serialisable(emit):
    """The provider unwrapped a numpy scalar and then threw the result
    away, returning the ORIGINAL for anything that was not a float -- so a
    numpy bool reached the encoder untouched and raised "Object of type
    bool is not JSON serializable". Numpy 2 calls `np.bool_` simply
    `bool`, which makes that message read like nonsense.

    It only surfaced once flag columns began being coerced to a real
    boolean dtype: before that a 0/1 column was float64 and was caught by
    the float branch."""
    parsed = _strict(emit({"flag": np.bool_(True), "off": np.bool_(False)}))
    assert parsed == {"flag": True, "off": False}


def test_numpy_ints_are_serialisable(emit):
    parsed = _strict(emit({"n": np.int64(7), "small": np.int32(3)}))
    assert parsed == {"n": 7, "small": 3}


def test_pandas_missing_markers_become_null(emit):
    import pandas as pd
    parsed = _strict(emit({"na": pd.NA, "nat": pd.NaT}))
    assert parsed == {"na": None, "nat": None}


def test_a_boolean_feature_column_round_trips(emit):
    """The shape that actually broke: a features payload carrying a
    boolean column's default and its missing marker."""
    import pandas as pd
    payload = {"features": [{"name": "promo", "kind": "boolean",
                             "default": np.bool_(False), "missing_pct": np.float64(6.1),
                             "observed": pd.NA}]}
    parsed = _strict(emit(payload))
    assert parsed["features"][0]["default"] is False
    assert parsed["features"][0]["missing_pct"] == 6.1
    assert parsed["features"][0]["observed"] is None
