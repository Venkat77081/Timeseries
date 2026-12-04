# Roadmap — steps 36 (Forecast), 37 (Monitor), 38 (Retrain)

Written 2026-09-24 against the code at commit `e1a1c37`. Every "already
there" claim below names the file that does it, so this can be checked
rather than believed.

The shape of the work is lopsided, and worth saying up front:

| Step | State | What it needs |
|---|---|---|
| **36 Forecast** | the arithmetic is **implemented and tested**; it is not *shown* | a screen and two guards — days, not weeks |
| **37 Monitor** | nothing persists after a forecast is returned | a store, an actuals path, a screen — the largest piece |
| **38 Retrain** | the pipeline exists; nothing versions or compares models | orchestration + a promotion rule — depends on 37 |

Steps 37 and 38 both need something the tool does not have today: **state
that outlives a session**. Everything before step 35 is one pass over one
file. Monitoring and retraining are about a model's life *after* that, so
the first real decision is where that lives (§0).

---

## 0. The prerequisite: a place for post-deployment state

Today `registry.py` stores `bundle.zip` + `meta.json` per saved model, on
disk, keyed by a random id. That is enough for "run this model again". It
is not enough for "how has this model been doing".

**Proposal:** extend the model store, do not introduce a database.

```
model_store/<model_id>/
  bundle.zip            (exists)
  meta.json             (exists)
  versions/             NEW  v1/, v2/ … each a full bundle + its own meta
  forecasts.jsonl       NEW  one line per forecast run, append-only
  actuals.jsonl         NEW  one line per observed actual, append-only
  monitor.json          NEW  the rolled-up scorecard, rebuilt from the two logs
  overrides.jsonl       NEW  one line per human edit to a forecast
```

Append-only JSONL because these are events, and because a crashed write
loses one line rather than the file. `monitor.json` is a **cache**: it
must be rebuildable from the logs alone, and there should be a test that
deletes it and asserts the numbers come back identical.

Why not SQLite: nothing here needs joins or concurrent writers, and the
current store is inspectable with `cat`, which has been worth a lot when
diagnosing the bundles. Revisit if a deployment ever needs many writers.

---

## 1. Step 36 — Forecast

### Already correct, and matching the specification

The inverse order specified is exactly what ships:

```
model output (model space)
  → transformer inverse: trend added back from the STORED line
  → variance inverse + bias correction  (mean only)
  → point forecast
lower/upper (model space)
  → variance inverse, no bias correction
  → prediction interval
```

- `ingest/variance.py:back_transform_forecast` — bias-corrects the mean
  (`retransform_mean_log` / `retransform_mean_boxcox` against the stored
  per-step `sigma2`) and inverts the bounds naively. The docstring already
  states the reason: without the correction the pipeline ships the
  conditional **median** as if it were the mean.
- `bundle_template/inference.py:from_model_space` — the only caller at
  inference, with the stored `sigma2`, extending the last value when a
  horizon past the validated one is requested (and warning about it).
- Trend: `preprocessing.json` carries `detrending: {type, intercept,
  slope}` and `_rebuild_transformers` reconstructs the transformer **from
  numbers** — `inference.py` never fits anything. The concern about
  refitting a trend on inference data does not apply here, by
  construction.

### Gaps worth closing

| # | Gap | Work |
|---|---|---|
| 36.1 | Nothing on screen shows the chain. When a forecast looks wrong, there is no way to see whether the trend, the transform or the model is responsible. | A "how this number was made" panel on the forecast screen: model-space value → +trend → inverse → bias correction → final, per horizon step. All five numbers already exist at inference; they are discarded. Return them under `stages` and render a small table. |
| 36.2 | The no-refit guarantee is documented, not asserted. | A test that runs a bundle twice — once on the training file, once on that file with a wildly different tail — and asserts the recovered trend line and every stored statistic are byte-identical. It would fail loudly if anyone ever "helpfully" re-estimated. |
| 36.3 | Bias correction is applied whenever a transform exists, with no way to see its size. | Report `bias_correction_pct` per step. If it is ever large (>5%), that is worth knowing: it means the residual variance is large, which is a statement about the model, not the arithmetic. |

Estimate: 2–3 days including tests. No new storage.

---

## 2. Step 37 — Monitor

Nothing here exists yet. The metric *functions* all do
(`ingest/metrics.py`), which is most of the arithmetic:

| Metric | Function | Notes |
|---|---|---|
| MAE | `mae` | ✓ |
| MASE | `mase` | ✓ against in-sample seasonal-naive MAE |
| sMAPE | `smape` | ✓ |
| Bias / ME | `bias` | ✓ absolute **and** relative % |
| Skill | `skill_score` | ✓ but **MSE-based**: `1 - MSE_model/MSE_naive` |
| Cov95 | `coverage_95` | ✓ but returns only the fraction |
| By-horizon | `by_horizon_mase`, `by_horizon_mae` | ✓ computed per fold, already shown at step 30 |
| Input drift | — | new |
| Target drift | — | new |
| Override impact | — | new |

### Two definition changes to make first

**Skill.** The specification says `1 - ModelError/SeasonalNaiveError`.
The implementation uses **squared** error. Both are standard; they are
not the same number, and a monitoring threshold written against one is
wrong for the other. Decide, name it in the field (`skill_mse` vs
`skill_mae`), and keep the existing MSE form under its own name so the
step 30–32 tables do not silently change meaning.

**Cov95 with counts.** `coverage_95` should return
`{coverage, n_observations, n_inside}`, not a bare fraction. The
suppression rule already in the code (`LOW_EVIDENCE_POINTS = 30`, which
withholds coverage/skill/R² below 30 points) is the same instinct — but
in production the counts must be *visible* rather than the metric
withheld, because 12 of 13 inside is worth showing as "12/13", never as
"92%".

### The data model

```jsonc
// forecasts.jsonl — appended by POST /api/models/<id>/predict
{"run_id": "...", "made_at": "2026-09-24T15:00:00Z", "bundle_version": 3,
 "origin": "2024-12-01", "mode": "continue", "horizon": 3,
 "rows": [{"date": "2025-01-01", "h": 1, "forecast": 1764.6,
           "lower": 1722.3, "upper": 1806.9}, ...],
 "input_digest": {"rows": 180, "last_date": "2024-12-01", "sha256": "..."},
 "feature_summary": {"<col>": {"mean": .., "std": .., "p05": .., "p95": ..}}}

// actuals.jsonl — appended by POST /api/models/<id>/actuals
{"date": "2025-01-01", "value": 1771.2, "recorded_at": "2026-02-01T09:00:00Z",
 "source": "upload|api"}

// overrides.jsonl
{"run_id": "...", "date": "2025-01-01", "was": 1764.6, "now": 1800.0,
 "who": "...", "why": "promotion", "at": "..."}
```

`h` (the horizon step) is recorded **per row** rather than derived later.
Deriving it after the fact means reconstructing the origin and the
calendar, and that is exactly where an off-by-one hides.

The `feature_summary` block is what makes input drift possible without
storing the customer's data: five summary numbers per column at forecast
time, compared against the same five stored at training.

### Scoring, on arrival

`POST /api/models/<id>/actuals` (a CSV of date,value, or JSON rows) joins
actuals to every forecast row with that date, and recomputes
`monitor.json`:

```jsonc
{"as_of": "...", "n_scored": 47,
 "overall": {"mase": 0.84, "mae": 42.1, "smape": 2.4,
             "bias": {"absolute": -3.2, "relative_pct": -0.2},
             "skill_mae": 0.16,
             "coverage_95": {"coverage": 0.91, "n_observations": 47, "n_inside": 43}},
 "by_horizon": [{"h": 1, "n": 17, "mase": 0.72, "bias": ...},
                {"h": 2, "n": 16, "mase": 0.81, ...},
                {"h": 3, "n": 14, "mase": 0.95, ...}],
 "drift": {"target": {"psi": 0.06, "verdict": "stable"},
           "inputs": {"<col>": {"psi": 0.31, "verdict": "shifted"}}},
 "overrides": {"n": 4, "mase_with": 0.88, "mase_without": 0.84}}
```

**By-horizon is the headline, not a detail.** The degradation example in
the specification (h1 0.72 → h12 1.43) is precisely what a single
aggregate hides, and the fold machinery already computes by-horizon
arrays — this is reusing `by_horizon_mase`, not inventing it.

**Drift** starts with PSI on 10 quantile bins (target and each numeric
input), thresholds 0.1 / 0.25 as the usual stable / moderate / shifted
bands. KS is a reasonable second opinion later; PSI first because its
bands are interpretable without a p-value conversation.

**Override impact** is the same metrics computed twice — with the
override, and with the model's original number. That is the only way to
answer "is the human helping", and it costs nothing extra to store.

### Screen

A step 36 screen per saved model: the scorecard, the by-horizon table,
the drift list, a plot of forecast vs actual over time with the interval
band, and an "add actuals" dropzone. The chart kit and hover readout
already built cover the plotting.

### Guard against a coverage illusion

Every number on that screen carries its `n`. Below the evidence floor the
screen shows `12/13 inside` rather than `92%`, and says why — the same
"suppressed, and here is the arithmetic" convention step 30 already uses.

Estimate: 8–12 days. The store, the actuals endpoint and the scorecard
are each independently shippable.

---

## 3. Step 38 — Retrain

### The rule this must not break

Not `old model + new data → refit → deploy`. The series' characteristics
are re-detected, because they move: the worked example in the
specification (m 24 → 168, Smooth → Intermittent, a structural break
appearing, XGBoost no longer eligible) is exactly what steps 14–21
already decide, and re-running them is the point.

### What a retrain run does

```
new data
  → validation (existing: schema, cadence, date order, min history)
  → steps 14–18   re-detect intermittency, missingness, outliers,
                  variance, seasonality
  → step 19–21    decision profile + gate + branch  (re-detects
                  frequency, seasonality, trend, structural break,
                  usable feature count, data sufficiency)
  → steps 22–27   features re-generated and re-selected
  → steps 28–31   shortlist, fit, rolling-origin validation, tuning
  → step 32       test-window gate
  → CHALLENGER bundle (not saved as a model yet)
  → compare against the INCUMBENT on the same evaluation windows
  → promote → versions/v<n+1>/   or   reject → keep incumbent, log why
```

Almost all of that is existing code driven by a different entry point.
The genuinely new parts are the comparison, the promotion rule and
versioning.

### Comparing fairly

The incumbent's stored metrics were produced on **its** split, of **its**
data, under whatever thresholds were set that day. Comparing a challenger
against that number is comparing two different experiments.

So: **re-score the incumbent.** The incumbent bundle can already forecast
any window (`inference.py --mode frozen`), so run it over the challenger's
evaluation windows and compute both scorecards from the same actuals with
the same metric code. Where the incumbent cannot cover a window (the new
data has columns it never saw), say so and refuse to promote on that
basis alone — a comparison that cannot be made is not a comparison the
challenger wins.

### The promotion rule, stated

> A challenger is promoted only when it improves the **primary** metric
> against the incumbent **on the same evaluation windows**, while
> satisfying every guardrail. Otherwise the incumbent stands.

```
Primary       MASE      (and Skill, reported beside it)
Guardrails    |bias relative| ≤ 10%        of the incumbent's or absolute cap
              Cov95 within [0.90, 0.99]    on ≥ 30 scored points
              MAE / sMAPE not worse by more than 5%
              n_evaluation_points ≥ min_eval floor for the cadence
              every window scored on both models, no partial credit
Tie-break     the incumbent. A tie is not an improvement.
```

The point of the guardrails is the case the specification names: a model
with a slightly better MASE and unusable interval calibration, or a
systematic bias, must not be promoted on the strength of the one number.
Each guardrail is configurable, each is shown as pass/fail with its
value, and a promotion blocked by a guardrail says which one.

### Versioning and rollback

`versions/v<n>/` holds the full bundle and the scorecard that promoted
it. `meta.json` gains `bundle_version`, `promoted_at`, `promoted_from`,
`promotion_scorecard`. Predict uses the current version unless asked
otherwise; a rollback is a pointer change, never a re-export, so the
bytes that were serving traffic are the bytes that come back.

### Screen

Step 38: incumbent vs challenger side by side, primary metric and every
guardrail with its value and verdict, the shared evaluation windows named,
and one **Promote** button that is disabled — with the reason — whenever a
guardrail fails or the comparison is not like-for-like.

Estimate: 10–14 days, most of it the fair-comparison harness rather than
the pipeline.

---

## 4. Suggested order

1. **§0 store** + **36.1 stages panel** — small, and 36.1 is the cheapest
   way to prove the store's write path in a screen people will use.
2. **37 metric definitions** (Skill naming, coverage counts) — touches
   the existing tables, so do it before anything depends on those fields.
3. **37 forecast/actuals logging + scorecard + screen** — usable on its
   own: even with no retraining, a model whose by-horizon MASE is drifting
   upward is worth knowing about.
4. **38 comparison harness** — needs 37's scoring to be trustworthy.
5. **38 promotion, versioning, rollback.**
6. **36.2 / 36.3** guards whenever there is a gap; they are small and
   independent.

## 5. Decisions needed before starting

1. **Skill on MAE or MSE?** The specification says error, the code uses
   squared error. This changes every threshold written against it.
2. **Where do actuals come from** — only file upload, or an endpoint a
   scheduler can post to? The store handles both; the screen differs.
3. **Guardrail numbers.** The ones above are defaults chosen to be
   defensible, not measured against your data.
4. **Retrain trigger** — manual only, on a schedule, or on a drift
   threshold? Manual is the honest start: automatic retraining on drift
   can chase a structural break down a hole, and by then nobody is
   watching the thing that changed.
