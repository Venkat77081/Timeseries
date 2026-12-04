# Phase A/B/C/D/E/E2/F/G — ingest, cleaning, profiling, preparation, eligibility, feature engineering, validation & tuning wizard

Implements the "Ingest Wireframes" design from the Claude Design handoff
bundle at the repo root (`README.md`, `chats/chat1.md`, `project/Ingest
Wireframes.dc.html`), across eight turns of the design: **Phase A (ingest,
option 1a — linear wizard)**, **Phase B (structural cleaning, option 2a —
one card per operation, continuing 1a's wizard)**, **Phase C (profiling &
missingness, option 3a — target plot first, then a column list you drill
into, continuing 1a/2a's wizard)**, **Phase D/E (split & leakage,
provenance, intermittency, missingness, outliers, variance, seasonality)**,
**Phase E2 (model eligibility: decision profile, the three-level gate,
branch select)**, **Phase F (ML feature engineering: fold-fitted
candidate generation, profiling, cleaning, pruning, selection)**, and
**Phase G, steps 28-35 (shortlist, real multi-library fitting,
rolling-origin base validation, hyperparameter tuning, the test-window
promotion gate, download selection, refit on full history, and deployable
bundle export)** — see the Phase G section below for the decisions behind
each.

- **Phase A**, one decision per screen, detection pre-filled: **file → parse
  settings → size gate → column roles**.
- **Phase B**, one card per operation, decisions inline, right after
  confirming roles: **dtypes → duplicates → sort/index/frequency → truncate
  the incomplete final period**.
- **Phase C**, read-only, right after applying cleaning: **target-over-time
  plot with anomaly flags + a per-column distribution report you drill into
  → missingness diagnosis (scattered vs. clustered) with recorded
  recommendations for Phase D**.
- **Phase D/E**, right after Phase C: **step 12 chronological train/
  validation/test split (gate check, rolling-origin CV fallback) → step 13
  target-missingness provenance (structural zero / recording outage /
  ambiguous) → per series, steps 14-18: intermittency diagnosis (Syntetos-
  Boylan quadrants), remaining-missing-observation handling (target +
  features), outlier detection (flag, don't delete), variance stabilisation
  (block test, log/Box-Cox), and seasonality assessment (additive vs.
  multiplicative)**. Every statistic from step 14 on is fitted on TRAIN rows
  only — that leakage rule is what step 12 locks in.
- **Phase E2**, right after Phase D/E: **step 19 builds a decision profile**
  (trend/seasonal strength, structural break, known-ahead exogenous
  variables, an estimated feature count) from everything steps 12-18 already
  computed; **step 20 runs every model/variant through a three-level gate**
  (a capability reference, hard blockers that disqualify with a recorded
  reason, then a soft ranking that reorders survivors but never removes
  one); **step 21 splits survivors into the classical and ML branches**
  Phase F/G would evaluate identically. The gate is deliberately permissive
  — its job is deciding what's *allowed to compete*, not predicting a
  winner. A checkbox per eligible/degraded row lets the user narrow which
  models actually get carried forward, on top of the wireframe's own
  "run everything eligible" default.
- **Phase F**, ML-branch only — skipped entirely when a series' eligible
  set from Phase E2 is classical-only: **step 22** instantiates one
  fold-fitted transformer per model family (linear vs. tree — they prune
  differently); **step 23** generates candidate features in controlled
  groups (calendar, holidays, target lags, rolling/expanding/differences,
  detrending, exogenous — future-known only); **step 24** profiles every
  candidate (structural head NaNs, near-zero variance, infinities); **step
  25** cleans (drop the unusable head rows, never backfill a lag,
  inf→NaN, fold-fitted imputation, flag-only outlier detection, re-check
  the real feature-to-data ratio against step 20's estimate); **step 26**
  prunes (constants, then a redundancy pass whose threshold differs by
  family) and selects (a fold-train-only filter); **step 27** reports the
  final fold `X_train`/`X_validation`, the selected feature list, and the
  transformer metadata that would ship to production. The country/region
  for holiday features is user-selectable (the `holidays` library's full
  supported-country list), not hardcoded.
- **Phase G (steps 28-33 of 28-35)**, both branches converge here: **step
  28** fits every model the user selected on the Phase E2 eligibility
  screen (no automatic top-2/3 cap — a user's checkbox choices are
  honoured, not silently overridden; defaults to every eligible/degraded
  row when nothing was explicitly recorded yet), always adding seasonal
  naive separately as the permanent benchmark; **step 29** fits every
  selected model for real, per rolling-origin fold — ETS (AICc-searched),
  ARIMA/SARIMA (ADF+KPSS differencing, AIC order search, Ljung-Box),
  Prophet, hand-written Croston/SBA/TSB, and Linear/RandomForest/XGBoost
  via Phase F's real per-fold feature transformer; **step 30** scores
  every fold on the full metric set (MASE/MAE/RMSE/MAPE/sMAPE/skill/
  bias/coverage/fold-wins/by-horizon) and flags caveats rather than
  leaving them for the user to spot. Fitting is genuinely long-running,
  so it runs as a background job the frontend polls. **Step 31** tunes
  only the models the user ticked, scoring trials on the validation folds
  with the base configuration always present as trial 0, so the search can
  only match or beat it; **step 32** scores base and tuned once,
  simultaneously, on the held-out test window and applies the promotion
  gate (`tuned < base × 0.97`, widened to `× 0.95` when the trial spread
  was wide) plus the hard floor that refuses anything losing to seasonal
  naive; **step 33** lists base and tuned side by side for download
  selection, showing rejected configurations disabled-with-reason rather
  than hiding them; **step 34** retrains every checked configuration on
  all available history (train + validation + test) with that row's exact
  hyperparameters, refitting the transformer as a new object and producing
  the run's first genuinely forward forecast; **step 35** exports one
  self-contained zip per configuration, each carrying a runnable
  `inference.py`, exactly pinned requirements, a readable
  `preprocessing.json` of every fitted statistic, the vendored
  feature-construction code, the training series and a reference forecast
  the bundle checks itself against.

Visual language (Kalam/IBM Plex Mono fonts, the off-white card palette, pill
buttons, the amber "needs a decision" treatment) is carried over from the
wireframe. A shared run-level breadcrumb (`A · ingest / B · clean / C ·
profile / D · split / E · prepare`) sits atop every Phase B-E screen so they
read as tabs of one run, not separate tools.

Unlike the wireframe (a static mockup with placeholder data), this is a
working implementation: the backend runs the real pipeline described in
`chats/chat1.md` end to end — format sniffing by byte signature,
encoding/delimiter/header detection, format-specific dataframe reading, the
size/emptiness gate, column-role inference, dtype coercion (currency/percent/
thousands-separator stripping, ambiguous dd/mm vs mm/dd date resolution,
Y/N-style booleans, category dtypes), duplicate handling (drop-identical vs.
aggregate-transaction-level), frequency inference + `asfreq`, truncating a
still-accumulating final period, real per-column distribution statistics
(histogram+KDE, boxplot, top-10 categories, boolean/datetime summaries),
target-over-time anomaly detection (outages, IQR outliers, a level-shift
changepoint scan, a variance-change scan), and per-series missingness
run-length diagnosis — against whatever file you upload.

## Layout

```
app/
  backend/
    app.py              Flask app: serves the API + the frontend
    ingest/
      detect.py          Step 1 — file format detection (signature, then extension)
      parse.py            Step 2/3 — encoding, delimiter, header-row sniffing; dataframe readers
      gate.py              Step 4 — size/emptiness gate
      roles.py              Step 5 — date/target/group-key/regressor inference
      freq.py                 Shared cadence classifier (hourly/daily/weekly/monthly/...)
      clean.py                  Steps 6-9 — Phase B structural cleaning
      profile.py                  Steps 10-11 — Phase C profiling & missingness
      split.py                      Step 12 — Phase D chronological split
      intermittency.py                Steps 13-14 — provenance, intermittency (ADI/CV²)
      impute.py                         Step 15 — remaining missing observations
      outliers.py                        Step 16 — outlier detection (robust z-score)
      variance.py                          Step 17 — variance stabilisation (block test, transforms)
      seasonality.py                        Step 18 — additive vs. multiplicative seasonality
      eligibility.py                          Steps 19-21 — Phase E2 model eligibility gate
      features.py                                Steps 22-27 — Phase F ML feature engineering
      folds.py                                      Step 30 — rolling-origin CV fold generation
      metrics.py                                      Step 30 — MASE/MAE/RMSE/MAPE/sMAPE/skill/bias/coverage
      modeling.py                                       Steps 28-29 — shortlist + real model fitting
      tuning.py                                           Step 31 — search spaces + the trial loop
      promotion.py                                          Step 32 — the promotion gate
      refit.py                                                Step 34 — refit on full history
      bundle.py                                                 Step 35 — the deployable zip
      registry.py                                                 Saved models + Predict
    jobs.py                In-process background job runner (steps 29-32 poll this)
    projects.py            Projects: named workspaces of resumable training runs, on disk
    tests/               pytest suite (test_ingest.py, test_clean.py, test_profile.py,
                          test_split.py, test_intermittency.py, test_impute.py,
                          test_outliers.py, test_variance.py, test_seasonality.py,
                          test_eligibility.py, test_features.py, test_folds.py,
                          test_metrics.py, test_modeling.py, test_tuning.py,
                          test_bundle.py, test_registry.py, test_app_caveats.py,
                          test_projects.py)
    requirements.txt
  frontend/
    index.html, styles.css, app.js   plain HTML/CSS/JS wizard (no build step)
```

## Run it

```
cd app/backend
pip install -r requirements.txt
python3 app.py
```

Then open http://localhost:8000 — the Flask app serves the frontend and the
`/api/*` endpoints from the same origin.

The dev server runs with `debug=True` but `use_reloader=False`: the debug
tracebacks are still there, but the process won't auto-restart when it
detects a file change. The auto-reloader watches every loaded module's
file, not just this project's — in one real environment that included an
unrelated site-packages library being reinstalled mid-session — and a
restart while a request is in flight kills that connection outright. On
this app's slower requests (cleaning/profiling a few hundred thousand rows
can take several seconds) that reads as a spinner stuck forever with no
error, not an actual hang in the ingest logic. If you're iterating on the
backend code itself, restart the process manually after each change.

## Projects

"Train a model" starts from a project: a named workspace holding training
runs. A run started inside one is saved as it goes and can be resumed at
the step it was left on, after a browser reload or a server restart.
"Train without a project" keeps the old in-memory behaviour.

Stored under `backend/project_store/` (override with
`FORECAST_PROJECT_STORE`), one folder per project:

```
project_store/<project_id>/project.json
project_store/<project_id>/runs/<file_id>/run.json      file, step left at, dates
project_store/<project_id>/runs/<file_id>/<upload>      the run's own copy of the file
project_store/<project_id>/runs/<file_id>/session.pkl   the server session, pickled
project_store/<project_id>/runs/<file_id>/ui.json       the wizard's browser state
```

The session is saved in the background after each request that touches a
run, and when one of its jobs ends. The browser's state is saved shortly
after each screen change. A request for a run the server no longer has in
memory loads it from disk, so a browser left open across a restart keeps
working.

Limits:

- A fit, tune or refit that is **running** when the server stops is lost:
  its thread lived in that process. The run comes back at that step, ready
  to start the job again. If only the browser was closed, the job is still
  running and is polled again on resume.
- `session.pkl` is a pickle. A run saved before a change to a class it
  holds may not load afterwards; the project screen then reports that it
  cannot be resumed.
- Saved models are linked to a project through the `file_id` of the run
  that produced them. Deleting a project keeps its saved models.

## Tests

```
cd app/backend
pip install pytest
python3 -m pytest tests/ -v
```

## API

All state lives server-side per uploaded file (`file_id`), in memory — this is
prototype-grade single-process storage, not meant for production persistence.

**Phase A**
- `POST /api/files` — multipart upload. Detects format by signature, and (for
  delimited text and Excel) sniffs encoding/delimiter/header row so the parse
  screen can render pre-filled.
- `POST /api/files/<id>/parse` — reads the file into a dataframe with the
  given (or auto-detected) settings. Also returns detected cadence
  (`frequency`), used to default the gate's seasonal period `m`.
- `POST /api/files/<id>/gate` — runs the size/emptiness gate for a given `m`.
- `GET /api/files/<id>/roles` — suggests date/target/group-key/regressor roles
  for each column, plus series stats (count, longest/shortest, how many are
  below the floor) for the suggested grouping.
- `POST /api/files/<id>/series` — recomputes series stats for a candidate
  date column + grouping keys, without committing anything.
- `POST /api/files/<id>/confirm` — validates and stores the final role
  selection.

**Phase B** (both require Phase A's roles to be confirmed first)
- `POST /api/files/<id>/clean/preview` — runs steps 6-9 against the confirmed
  columns with the current decisions (`dtype_decisions`, `agg_overrides`,
  `freq_override`, `truncate`) and returns the full cleaning report, without
  committing anything — used for live updates as the user resolves decisions.
- `POST /api/files/<id>/clean/apply` — same computation, but refuses (400) if
  any blocking dtype decision is still unresolved; on success stores the
  cleaned dataframe as the finalized Phase B output.

**Phase C** (all require Phase B cleaning to be applied first — read-only:
none of these endpoints change the stored data)
- `GET /api/files/<id>/profile/columns` — step 10: one distribution profile
  per confirmed column (numeric: count/missing/mean/median/std/quantiles/
  IQR/skew/excess-kurtosis/zero+negative counts/histogram+KDE/boxplot;
  categorical: cardinality/mode/top-10; boolean: true/false split; the
  date/index column: span/frequency/gap count/longest gap).
- `GET /api/files/<id>/profile/target?series=<key>` — step 10's target-over-
  time: the plotted series (nulls preserved as gaps), detected outage runs,
  IQR-based outliers, a level-shift changepoint scan, a variance-change
  scan, and the list of available series (from `group_keys`) to switch
  between.
- `GET /api/files/<id>/profile/missingness` — step 11: per confirmed
  column, missing %, run-length pattern (scattered vs. clustered, computed
  per series so a run never spans two different series' data), and a
  recommendation with decision options where one applies.
- `POST /api/files/<id>/profile/record` — records the user's missingness
  decisions (`{decisions: {column: 'mark_outage'|'start_after_gap'|
  'treat_as_missing'|'drop'|'keep'}}`) for Phase D to act on — profiling
  itself never fills, clips, or drops anything.

**Phase D/E** (all require Phase B cleaning to be applied first)
- `GET /api/files/<id>/series-options` — the same series picker Phase C
  uses, reused here for the per-series steps 14-18.
- `GET|POST /api/files/<id>/split` (step 12) — `GET` previews a split for a
  given `horizon`/`seasonal_period` (query params, defaulting to the
  current session values); `POST` persists the choice (`{horizon,
  seasonal_period}`) for every downstream step. Returns the gate check
  (`n >= max(5h, 3m, 30)`), the train/validation/test window table (rows/
  start/end/%), the chronological-ordering assertion, and — for grouped
  data — a per-series gate check flagging short-history series for
  rolling-origin CV instead of a forced three-way split.
- `GET /api/files/<id>/provenance` (step 13) — per series, how much of the
  target is missing and what it would look like under both provenance
  assumptions (`zero_pct_if_zero` vs. `zero_pct_if_unknown`). Runs on the
  whole cleaned dataset, not just train — this is a business-provenance
  decision, not a fitted statistic, so (per spec) it carries no leakage
  risk.
- `POST /api/files/<id>/provenance` — records `{decisions: {seriesKey:
  'structural_zero'|'recording_outage'|'ambiguous'}}`; `structural_zero`
  series get their target gaps filled with 0 from here on, everything
  else (including the default) keeps NaN.
- `GET /api/files/<id>/intermittency?series=<key>` (step 14) — ADI, CV²
  (`null`, never `inf`, when undefined), the Syntetos-Boylan quadrant
  label, `observed_frac` (and a low-confidence flag below 0.90), and, for
  a still-ambiguous series, the diagnosis computed under both provenance
  assumptions side by side plus a temporal-aggregation candidate check.
  All fitted on that series' TRAIN rows only.
- `GET /api/files/<id>/missing-observations?series=<key>` (step 15) — the
  target's remaining gap runs classified (short_gap → time-interpolated,
  long_outage → kept NaN and flagged, or surfaced to the user), and, for
  every regressor, a train-fit imputation plan (numeric: skew/IQR-driven
  mean-or-median; categorical: mode or an explicit "Unknown"; boolean:
  mode, or a `False` default when the column name reads as an event flag;
  datetime: forward-fill-in-group or retain NaT) plus whether a
  missingness indicator is recommended.
- `GET /api/files/<id>/outliers?series=<key>` (step 16) — robust z-score
  outliers (median/MAD from train), run on *every* confirmed numeric
  column (target + regressors), not just the target — a wide file can
  flag points across many columns, so the response is grouped one entry
  per column (`{column, role, flagged_count, resolved_count, max_abs_z,
  points: [...]}`) rather than one flat list. Only the target column is
  routed to the intermittent-series path (zero periods excluded, a higher
  threshold) when step 14 labeled it Intermittent or Lumpy; every
  regressor always uses the standard path — intermittency is a property
  of the target's demand pattern, not a regressor's. Flags points; never
  removes or alters them on its own — each point's `treatment` (`null`
  until reviewed) is whatever `POST` below last recorded for it.
- `POST /api/files/<id>/outliers` — records one or more flagged points'
  reviewed treatment in one column: `{series, column, date|dates,
  treatment: "keep_as_is"|"holiday_regressor"|"winsorize"|null}` (`date`
  for a single point, `dates` — a list — for a bulk selection, applied
  identically either way). Only `"winsorize"` changes data — clipped to
  that column's own train 1st/99th percentile from then on, which every
  step 16+ statistic *for that column* (including this same endpoint's
  own next call) is fitted against; `"keep_as_is"`/`"holiday_regressor"`
  just annotate the point for review purposes. `null` clears a previous
  decision.
- `GET /api/files/<id>/variance?series=<key>` (step 17) — skipped
  (`transform=None`) for Intermittent/Lumpy series; otherwise the
  chronological block-mean/block-std test (with a real p-value, no scipy
  dependency — see below) and, if variance is significantly level-
  dependent, the accepted log1p/Box-Cox transform (only kept if it
  measurably improves the block-test slope on train).
- `GET /api/files/<id>/seasonality?series=<key>` (step 18) — additive vs.
  multiplicative, assessed by comparing seasonal amplitude across
  chronological blocks (never inferred from step 17's slope). Always runs,
  including for intermittent series.
- `POST /api/files/<id>/prepare/finish` — marks Phase E complete. Step 24
  (the label → model-family routing table) is explicitly out of scope
  here per the spec ("two copies of the routing table will drift apart") —
  this app only ever emits diagnostic labels, never a routing decision.

**Phase E2** (all require Phase B cleaning to be applied first; steps 19-21
are all fitted on that series' TRAIN rows, consistent with steps 14-18)
- `GET /api/files/<id>/eligibility?series=<key>` — step 19's decision
  profile (`n`/`m`/`h`, the step-14 intermittency label, `zero_pct`,
  `n_nonzero_events`, `negative`, `observed_frac`, `gap_pct`,
  `trend_strength`/`seasonal_strength` from a from-scratch classical
  decomposition, `structural_break`, `known_ahead_exog` per regressor,
  `estimated_feature_count`, `detrending_mode`, `erratic_sparse`), then
  step 20's full model/variant table (`{id, model, variant, family,
  status: "eligible"|"degraded"|"disabled"|"disqualified", reason,
  description, rank, rank_arrow, score, selected}` — `description` is a
  plain-English restatement of `reason` for a non-technical reader; the
  frontend leads with it and shows `reason`'s technical detail as a small
  caption), counts, the `no_model_eligible` terminal
  flag + note when nothing survives, the classical/ML eligible lists, and
  a branch summary. `selected` defaults to every eligible/degraded row
  until the user (or a prior call to `/eligibility/select`) narrows it.
- `POST /api/files/<id>/eligibility/config` — updates `detrending_mode`
  (`"auto"|"off"|"forced"`) and/or a subset of `thresholds` (any of
  `arima_min_rows, prophet_min_rows, rf_min_rows, xgb_min_rows,
  min_nonzero_events, trend_strength_threshold, erratic_sparse_zero_pct`)
  for this session — the wireframe's "edit config" panel. Persists across
  series; every `GET /eligibility` call re-evaluates the gate against the
  current config, never a cached result.
- `POST /api/files/<id>/eligibility/select` — records `{series,
  selected: [rowId, ...]}`, the model/variant rows (by `"Model::Variant"`
  id) the user wants carried into Phase F/G — the checkbox layer added on
  top of the wireframe's single "Run both branches" button. Only
  eligible/degraded rows are ever accepted; the gate itself is never
  bypassed by a selection.

**Phase F** (ML branch only; all require Phase B cleaning applied. The
"fold" is the existing train/validation split from step 12 — this app has
no rolling-origin CV loop, so there's one fold, not several; see the
design-decisions note below)
- `GET /api/holiday-countries` — the `holidays` library's full supported
  list, `{code: [subdivision codes]}`, ISO 3166-1 alpha-2 only (its
  alpha-3 duplicates are filtered out). Powers the country/subdivision
  picker; no file_id needed.
- `GET /api/files/<id>/features?series=<key>&family=linear|tree` — runs
  steps 22-27 for one series and one model family. If the series'
  Phase E2 eligible set is classical-only, returns `{skipped: true,
  reason}` immediately — nothing is generated. Otherwise returns:
  `available_families` (which of `linear`/`tree` actually have an
  eligible model this series); per-candidate `candidates` (`{group, name,
  how, library, status: "kept"|"pruned"|"skipped"|"rejected"|"excluded"|
  "applied", reason}`) grouped by `calendar`/`holidays`/`target_lags`/
  `rolling`/`exogenous`/`detrending`; `generated_count`/`kept_count`/
  `usable_training_rows`/`dropped_head_rows`/`ratio`; `lag_collision_widened`
  (true when h≈m forced the widened lag set); `linear_reclassification`
  (step 25.5 — the realised feature count re-evaluated against the same
  step 20C bands, `null` for the tree family); `outliers_flagged` (robust-z
  count per feature, train-fold only, flag-only); `pruning` (`threshold`/
  `constants_dropped`/`redundant_dropped` for the pairwise-correlation
  pass, plus `vif_threshold`/`vif_dropped` for the linear-family-only VIF
  pass — `null`/`0` for the tree family) and `selection` metadata;
  `libraries_used` (computed from what was actually kept, not a
  fixed list); `final_shape` (`{train: [rows, cols], validation: [rows,
  cols]}`); and `transformer_metadata` (the step 27 persisted-object
  shape: `features, detrending_model, imputation, scaler, feature_selector,
  forecast_strategy, horizon, model_family, calendar_config`).
- `POST /api/files/<id>/features/config` — updates `forecast_strategy`
  (`"direct"|"recursive"`), `country`/`subdiv` (changing `country` resets
  `subdiv`, since a subdivision code is country-specific), and/or
  `feature_budget` (the step 26.4 selection cap) for this session.

**Phase G** (steps 28-33; both branches converge here; requires Phase E2's
eligibility to have run — Phase F is optional, only consulted for models
in the ML family)
- `POST /api/files/<id>/fit/start` — kicks off steps 28-30 as a background
  job for one series (`{series}`, `null`/omitted for the ungrouped case)
  and returns `{job_id}` immediately. Recomputes eligibility fresh (never
  trusts a stale cached result) and, if `no_model_eligible`, skips
  straight to a drift/mean fallback rather than fitting anything.
  Shortlists exactly the models the user checked via
  `POST /eligibility/select` (defaulting to every eligible/degraded row
  when nothing was recorded yet) — no automatic top-N cap.
- `GET /api/files/<id>/fit/status?job_id=<id>` — poll endpoint:
  `{status: "running"|"done"|"error", progress: {current, total,
  message}, result?, error?}`. On the fallback path, `result` is
  `{is_fallback: true, fallback: {mean, lower, upper}, note}`. On the
  normal path, `result` is `{n_folds, folds: [...], rows: [...],
  pre_ticked, forecast_strategy, horizon, seasonal_period}`, where each
  row is `{model, variant, family, failed, mase, mae, rmse, mape,
  mape_excluded, mape_total, smape, skill, bias_pct, coverage_95,
  fold_wins, fold_total, by_horizon_mase, tunable, caveats,
  is_benchmark, fit_label, fold_metrics}`, sorted by MASE with the
  benchmark row pinned last regardless of its own score. `caveats` is
  populated (not left for the UI to derive) per the spec's own rules:
  MAPE suppressed on intermittent/lumpy series, coverage below 0.95, bias
  beyond ±5%, fewer than 3 of 5 fold wins, or losing outright to the
  benchmark. `tunable` is `false` for the benchmark and for any family
  step 31 has nothing left to search (Seasonal Naive, ETS, ARIMA,
  SARIMA). `fold_metrics` carries each fold's full metric set for the
  RESULT drill-down.
- `POST /api/files/<id>/tune/start` — kicks off steps 31-32 as one
  background job: `{series, tune: ["Model::Variant", ...]}`. An empty
  `tune` list is valid and skips straight to the test-window scoring —
  the gate's hard floor still has to be applied. Returns `{job_id}`.
- `GET /api/files/<id>/tune/status?job_id=<id>` — same polling shape as
  `/fit/status`. `result` is `{rows, benchmark_test, no_test_window,
  no_model_helped, tuned_count, search_space, budget, promotion_margin,
  wide_spread_margin, pre_ticked}`. Each row is `{model, variant, family,
  base, tuned}` where `base` is `{val_mase, test, status, recommended,
  not_eligible, not_eligible_reason}` and `tuned` (or `null`) adds
  `{n_trials, n_scored, best_params, median_val_mase, spread_ratio,
  wide_spread, promoted, delta_pct, gate_reason, stopped_reason}`.
  `status` is one of `superseded`/`promoted`/`recommended`/`rejected`/
  `not tuned`/`not eligible`, applied per step 32's outcome table.
- `POST /api/files/<id>/refit/start` (step 34) — `{series, picks:
  ["Model::Variant::base|tuned", ...], forced: [...]}`. Retrains each
  checked configuration on all available history with its stored
  hyperparameters. Returns `{job_id}`.
- `GET /api/files/<id>/refit/status?job_id=<id>` — same polling shape.
  `result` is `{series_key, results, n_rows, horizon, history_end,
  no_picks, n_failed}`; each entry is `{key, model, variant, config,
  params, n_rows, history_start, history_end, origin_date, forecast:
  [{date, mean, lower, upper}], label, info, error, test_metrics,
  val_mase, forced_override, recommended}`. Estimators and transformers
  stay server-side — they never cross the wire.
- `GET /api/files/<id>/bundles/manifest?series=<key>` (step 35) — one row
  per exportable bundle with its filename, byte size and full file
  listing, plus `comparison` and `multi`. Every zip is assembled for real
  to answer this, so the screen never offers a download that then fails.
- `GET /api/files/<id>/bundle?key=<Model::Variant::config>&series=<key>` —
  streams that one configuration's zip.
- `GET /api/files/<id>/bundles?series=<key>` — every selection at once: a
  folder of independently runnable zips plus `comparison.csv`, or the
  single zip directly when only one was selected.

### Saved models and Predict

Outside the wizard's step order, because a saved model outlives the
session it was trained in.

- `POST /api/files/<id>/models` `{series, key, name}` — saves that
  configuration's bundle to the on-disk registry under `name`. Returns
  the stored record. `409` when the name is taken (case-insensitively).
- `GET /api/models` — every saved model, newest first.
- `GET /api/models/<model_id>` · `PATCH` `{name}` · `DELETE`.
- `GET /api/models/<model_id>/bundle` — the same zip step 35 serves.
- `POST /api/models/<model_id>/upload` (multipart `file`) — stages a file
  and returns the **column check** before anything runs: `{ok, exact,
  missing_required, missing_other, extra, expected, found, message}`.
- `POST /api/models/<model_id>/predict` `{upload_id, mode?, horizon?}` —
  runs the saved bundle against that upload. `409` when the column check
  did not pass. Returns `{ok, rows:[{date, forecast, lower, upper}], csv,
  summary, warnings, seconds}`, or `{ok:false, error}` when the bundle
  itself refuses (wrong cadence, too little history, checksum mismatch).

The registry lives at `app/backend/model_store/` (override with
`FORECAST_MODEL_STORE`), one folder per model holding `bundle.zip` and
`meta.json`.

## Performance on large files

Phase B's first implementation worked correctly on small test files but hung
in practice on a real ~390k-row single-series file — confirming column roles
never returned. Root causes, found by profiling directly against a
reproduction of that file (`tests/test_clean.py` now pins all three as
regression tests):

1. The step 8 "recent activity" bar strip was a `groupby(date).apply(...)`
   over *every distinct period in the file* — fine at wireframe scale,
   catastrophic with hundreds of thousands of groups. It now only inspects
   the handful of periods it actually displays.
2. A single bad/sentinel date (a mistyped year, a `9999-12-31` "no end date"
   placeholder) could make `asfreq` try to materialize a millennia-long
   calendar index. A group whose estimated period count would blow past
   `MAX_PERIODS_PER_GROUP` (`ingest/clean.py`) is left un-reindexed instead of
   attempting it.
3. Numeric coercion (currency/%/thousands-separator stripping) ran a Python
   function per cell via `.map(...)`; it's now fully vectorized with pandas
   string ops.
4. `_resolve_date_column` tries both `dayfirst=True` and `dayfirst=False` to
   resolve ambiguous dd/mm-vs-mm/dd dates — but `pd.to_datetime(...,
   dayfirst=True)` was observed to be 100x+ slower than `dayfirst=False` on
   *identical, unambiguous* data (reproducible in this environment; looks
   like a pandas quirk, not something specific to messy data). Since the
   `dayfirst=True` attempt only matters when the data is genuinely
   ambiguous, it's now skipped entirely whenever `dayfirst=False` already
   parses cleanly and monotonically — the common case.

Net effect on the ~390k-row file used to reproduce this: Phase B went from
hanging indefinitely to completing in under 2 seconds.

The frontend also had a separate, compounding bug: `doConfirm()` didn't
re-render after switching to the Phase B screen until *after* the (then
slow) cleaning preview had already finished — so during a real hang, the UI
looked frozen with no visible transition at all. It now renders the "looking
at the confirmed data…" state immediately, before that request even starts.

**Also found while testing Phase C on a realistic file**: header-row
detection (step 2) counted only *non-empty* cells per row to find where
junk rows end and the real header begins. A data row with a legitimately
missing value (a blank cell, delimiter still present) has one fewer
non-empty cell than a fully-populated row — so any file where an early
data row happened to have a blank value could get its field count confused
with a junk row's, misdetecting the header entirely. Fixed to count the
*total* number of split fields per row instead (a junk row has genuinely
fewer fields — no delimiter at all — which is the real structural signal;
a missing value still has a field there, just an empty one).

**Also found from a real ~500k-row single-series upload getting stuck on
the "profiling the cleaned data…" screen for minutes**: three separate
issues in Phase C, again only visible at real scale:

1. The target-over-time level-shift scan recomputed `.mean()` on a fresh
   slice at *every* candidate split point — O(n²). At a few hundred
   thousand points that's tens of billions of operations, a multi-minute
   hang on an endpoint meant to feel instant. Rewritten with a cumulative
   sum so every split's before/after mean is an O(1) lookup — O(n) total,
   same "maximize the standardized mean difference" result.
2. `list_series_options` and series selection both iterated
   `df.groupby(group_keys)` directly, which materializes *every* group's
   own dataframe just to read its length or pick one of them — the same
   copy-the-whole-dataframe cost as Phase B's earlier `recent_bars` bug,
   here paid on every `/profile/target` request. Switched to `.size()`
   (a lightweight aggregation, no per-group materialization) for sizing,
   and a boolean mask for selecting one series.
3. The histogram+KDE curve built a full `grid_size × n` distance matrix
   with no cap on `n` — fine for display (only ~100 points are ever
   plotted) but several seconds of wasted work once a column has hundreds
   of thousands of values. Large columns now estimate the KDE curve from
   a deterministic 5,000-point subsample; every other statistic (mean,
   quantiles, skew, the histogram itself, …) still uses the full column.

Net effect on the ~500k-row file used to reproduce this:
`/profile/target` went from 2+ minutes to ~2 seconds, `/profile/columns`
from ~6.6s to ~0.1s.

**Also found from a report that a realistic ~390k-row, 17-column file
("3,89,496 rows and 17 columns") was still slow end-to-end** even after all
of the above — wide files hit different bottlenecks than the earlier
single-column reproductions, since several fixed-cost-per-column issues now
multiply by column count, and one bug only shows up once a file has several
low-cardinality-looking columns at once:

1. `read_dataframe`'s delimited-file path used `pd.read_csv(...,
   engine="python")`. The Python engine is dramatically slower than the
   default C engine (tens of seconds vs. ~1s at a few hundred thousand
   rows) and nothing here needs it — single-character delimiters,
   `encoding_errors`, and `on_bad_lines` are all fully supported by the C
   engine. Removed.
2. `infer_roles`' date-column search calls `_date_parse_rate` once per
   column, and pandas' date parser falls back to slow per-element
   `dateutil` parsing on any column it can't confidently match to one
   format — which is most non-date columns, and that fallback can be
   pathological on specific values (a `"$12.34"`-style price column alone
   measured ~9s at ~400k rows). Fixed with the same idea as the KDE
   subsampling above: check a 200-row sample first, and skip the
   full-column parse entirely if nothing in the sample looks date-ish. A
   real date column loses nothing (it parses the same in the sample as
   the full column); only columns that were never going to match get
   skipped.
3. **The most severe of this round**: `infer_roles`' grouping-key search
   suggests *any* non-numeric column with 2-500 unique values as a group
   key. Percent/currency-formatted numeric columns (`"13%"`, `"$20.00"`)
   fail plain `pd.to_numeric` and fell into this bucket, and so did every
   *string*-valued boolean flag (`Y`/`N`, `yes`/`no`, `True`/`False`) —
   only numeric `0`/`1` flags were ever checked. One misclassified column
   is harmless; a realistic 17-column file had five of them (a percent
   discount column and four Y/N-style flags), and each one *multiplies*
   the number of distinct groups downstream — `store × region` (2 real
   keys, ~400 series) became `store × region × discount_pct × 4 flags`
   (up to ~1.9M possible combinations), which turned every later
   `groupby(group_keys)` in Phase B/C into a scan of hundreds of thousands
   of near-singleton groups instead of ~400 real series. Fixed by:
   reusing `clean.py`'s `coerce_numeric_series` (strips currency/%/commas
   before parsing) so these numeric-with-symbols columns are recognized as
   numeric in the first place, and by checking *every* column (not just
   already-numeric ones) against the same boolean-flag vocabulary
   `clean.py` uses to actually coerce booleans later, so string flags are
   suggested as regressors instead of group keys — matching what the
   roles.py docstring always said should happen ("grouping keys:
   low-cardinality strings... exogenous regressors: remaining
   numerics/flags"), just not what the code did.
4. That same non-numeric-column-with-≤2-values check (`_is_flag`) used to
   stringify every unique value with a Python set comprehension before
   ever looking at cardinality — fine for a true flag column, needlessly
   expensive if run on a high-cardinality column first (a price or an id
   can have as many unique values as rows). `clean.py`'s
   `try_boolean_series` (now reused for this) already gates on cardinality
   before stringifying anything, and `coerce_numeric_series`'s own numeric
   detection gets the same sample-pre-check treatment as date detection
   above, skipping the full-column strip-and-parse for columns that are
   obviously not numeric at all.
5. `compute_missingness` (step 11) looped over columns on the outside and
   re-ran `df.groupby(group_keys)` + `sort_values` on *every series* inside
   that loop for *each column* — at ~400 series and a dozen-plus regressor
   columns, the same sort was repeated a dozen-plus times. Fixed by
   grouping and sorting once, then walking every column within each
   already-sorted group.

Net effect on the ~390k-row, 17-column file used to reproduce this: before
these fixes the pipeline did not complete at all in a reasonable time (the
group-key explosion alone turned a 400-series groupby into one with
hundreds of thousands of near-empty groups). After: parse ~2.7s, roles
~5.0s (correctly returning the real `store × region` group keys, not the
inflated set), clean/preview ~5.3s, clean/apply ~5.5s, profile/columns
~0.4s, profile/target ~0.1s, profile/missingness ~1.7s — full pipeline
end-to-end in ~21s.

**Also found from a real single-series, 17-column, ~390k-row *hourly*
weather file that crashed on the step 10 profiling screen** (a `RangeError:
Maximum call stack size exceeded` in the browser console, thrown from the
target-over-time chart): `analyze_target_over_time` returned the full,
uncapped `dates`/`values` arrays for the line chart — several hundred
thousand points for a real single-series upload with no group keys to
split the row count across. The frontend's chart renderer then computed
`Math.min(...values)`/`Math.max(...values)`, which spreads every array
element as an individual function argument; past roughly tens of thousands
of elements that blows the JS engine's argument-count limit and crashes
the whole render, taking the rest of the screen down with it (visible as
the wizard stepper freezing on "profiling the cleaned data…" with no
further console output about *why*). Fixed on both ends:

1. Backend: the chart series is now capped at `CHART_MAX_POINTS` (2,000)
   via even index sampling, computed only *after* every full-resolution
   stat (outage runs, outliers, level shift, variance change) has already
   been found on the untouched data — thinning the plotted points never
   changes what gets detected, only how many the frontend has to draw. A
   300px-wide chart was never showing more than a few hundred distinct
   pixels' worth of signal from the full series anyway.
2. Frontend: replaced the spread-based min/max with a plain loop (no
   argument-count ceiling, safe at any size), and changed how outage/
   outlier/level-shift markers find their x-position — from an exact
   lookup in the `dates` array (broken once that array is downsampled, since
   an exact diagnostic date may no longer be one of the plotted points) to
   linear interpolation against the series' actual date range. The y-scale
   also now folds in outlier values specifically, so a real outlier stays
   visible even if the downsampled line itself no longer passes through it.

Verified against the actual reported file (389,496 rows, 17 columns,
hourly, single series) end-to-end through a real browser session
(Playwright) — the full wizard now completes file → parse → check → roles
→ clean → profile → missingness → done with no console errors, and the
target-over-time chart renders correctly across the full 1980–2024 date
range.

## Notes / deviations

- The wireframe's header-row junk-row detection is written under "step 2
  (delimited text only)" but its own example screenshots a junk-row header
  situation on an **xlsx** file — so header-row detection is implemented for
  both delimited text and Excel here, not just delimited text.
- Column-role suggestion follows the written spec ("exogenous regressors —
  remaining numerics/flags") rather than the wireframe's specific mock data,
  where a binary `promo` flag happened to default to "Ignore" — that was
  particular to the mock, not a rule stated in the spec.
- The date column is further distinguished as **date** vs **datetime**: if its
  values carry a time-of-day component (e.g. `1980-01-01T00:00`), it's
  labeled "Datetime" in the roles screen, not "Date". This also drives the
  seasonal period `m` the size gate defaults to — the spacing between
  consecutive timestamps is used to guess cadence (hourly → m=24, daily →
  m=7, weekly → m=52, monthly → m=12, quarterly → m=4, yearly → m=1) instead
  of always assuming monthly, which would badly understate the gate's floor
  for sub-daily data. The user can always override `m` by hand.
- **Phase B dtypes screen shows every confirmed column, not just flagged
  ones** — a deliberate departure from the wireframe's mock, which only
  showed the two columns needing attention plus a one-line "auto:" summary
  for the rest. Every column gets a full row (detected dtype, failure info)
  with an editable **kind** dropdown (date/numeric/boolean/category/text/
  drop) that works regardless of the column's Phase A role — you can force
  a regressor to stay text, a group key to be read as numeric, a date
  column to be treated as text, etc. A column blocks "Apply cleaning" only
  when its *current* kind fails on >30% of values (this now also applies to
  a badly-parsing date column, which the wireframe's own scope didn't
  cover); explicitly re-picking a kind — even the one already applied —
  counts as resolving it. Forcing an arbitrary column to "boolean" when its
  values aren't a recognized Y/N-style vocabulary falls back to "has a
  value → true" rather than guessing which words count as truthy.
- **Raw preview (step 2) renders as an aligned table**, not the wireframe's
  arrow-joined text lines — each row is a CSS grid matching the header
  row's column count, so values line up like a spreadsheet. Clicking a row
  still sets the header row, same as before.
- **Booleans, literally per spec**: any column whose value vocabulary is a
  subset of `{y, n, yes, no, true, false, t, f, 1, 0}` (case-insensitive, ≤2
  distinct values) becomes a real boolean in step 6 — including plain `0/1`
  flag columns, not just `Y/N`-style ones, per "Booleans stored as Y/N,
  yes/no, 1/0, T/F → map to real booleans."
- **Ambiguous dates**: both `dayfirst=True` and `dayfirst=False` are parsed;
  the one producing a more monotonic, more evenly-spaced sequence wins (ties
  broken by fewer parse failures). Two-digit years are handled by pandas'
  own pivot rule, not special-cased.
- **Frequency inference is per-series**: `asfreq` runs independently within
  each group-key combination (each series keeps its own date range), not
  across the whole file — a gap in one SKU/region series doesn't inject NaN
  rows into an unrelated series.
- **Truncation applies uniformly**: the incomplete-final-period cutoff is
  computed once (today's date against the last period's calendar boundaries)
  and applied to the whole dataset, not per series — matching the
  wireframe's "168 series unchanged" framing (the cutoff date is the same
  for every series; only rows past it are dropped, so series with no data in
  that period are unaffected).
- **Missingness pattern is one classification per column**, not per run —
  the wireframe's own mock shows two separate cards for the same column
  ("units · clustered — 1 run of 60 days" and, separately, "units ·
  scattered — 4 isolated nulls"), implying a column can have both a big
  outage *and* unrelated scattered nulls elsewhere. This implementation
  classifies each column once, using its *longest* run (clustered if it
  exceeds `SCATTERED_RUN_MAX` periods) — simpler, and the one number that
  actually matters for the outage-vs-missing decision, at the cost of not
  separately calling out smaller scattered nulls in an otherwise-clustered
  column.
- **KDE is a small dependency-free implementation** (Gaussian kernel,
  Silverman's rule-of-thumb bandwidth) rather than pulling in scipy for one
  curve — real density estimation, just not scipy's.
- **Level-shift and variance-change detection are genuine (if simple)
  changepoint scans**, not canned always-split-at-the-midpoint heuristics:
  level shift is a sup-Wald (Quandt) scan for a step in the series *after*
  a trend and a seasonal profile have been removed; variance change
  compares the first and second half's standard deviation. Both are
  threshold-gated (`LEVEL_SHIFT_MIN_T`/`LEVEL_SHIFT_MIN_SIGMAS`,
  `VARIANCE_CHANGE_RATIO` in `ingest/profile.py`) so a stable series
  reports nothing detected. See the 2026-09-24 note at the end of this
  file for why the trend has to come out first.
- **KDE subsamples above 5,000 points** (`KDE_MAX_SAMPLE` in
  `ingest/profile.py`), seeded deterministically so the same file always
  produces the same curve. Only the KDE curve is affected — count, mean,
  median, quantiles, skew, kurtosis, and the histogram itself always use
  every row.

### Phase D/E design decisions

- **Split boundary: one shared, absolute calendar cutoff, not a per-series
  relative tail.** Every series is judged against the same "as of today,
  predict the next h periods" window (test = the last `h` periods of the
  *whole* dataset's date range, validation the `h` before that). A short
  series that stopped reporting before the test window starts legitimately
  contributes 0 rows to validation/test — that's not a bug, and it's what
  makes the ordering assertion (`train.max < validation.min < test.min`)
  hold by construction rather than needing to be checked per series. Step
  12's own gate formula (`n >= max(5h, 3m, 30)`) is then evaluated
  *per series* against that series' own period count *within train*,
  flagging short-history series for rolling-origin CV instead of a forced
  three-way split — this is the "27 series fail the gate" reporting line,
  layered on top of the shared global cutoff rather than replacing it.
- **Step 13 (provenance) is exempt from the train-only leakage rule** —
  per spec, the fill it applies "derives from file provenance, not from a
  computed statistic, so it carries no leakage risk and may sit either
  side of the split." It's computed on the whole cleaned dataset; step 14
  onward is train-only.
- **No persisted "was this row created by asfreq()" column.** Step 13's
  actual computation doesn't need that distinction — Phase B's `asfreq`
  already defaults to `NaN`, never 0, so every target gap (however it
  arose) is exactly what step 13 classifies. The spec's "asfreq() creating
  a timestamp does not imply zero" is guidance that the pipeline already
  follows by default, not a requirement to track row provenance
  separately.
- **CV² is `null` in the JSON, never `Infinity` or a bare `NaN` literal**
  — Python's `json` module will happily emit non-standard `NaN`/`Infinity`
  tokens that break a strict `JSON.parse` in the browser. Every ADI/CV²/
  skew/variance-slope computation across steps 14-18 is guarded so an
  undefined statistic serializes as `null`, matching the spec's own "CV²
  is NaN, not inf, when undefined... forces explicit handling" reasoning
  one level further, into the wire format.
- **The block-variance-test p-value is a real p-value, not a rounded
  correlation heuristic** — computed via the regularized incomplete beta
  function (`ingest/variance.py`), the standard route from a t-statistic
  to a p-value, implemented from scratch since this project has no scipy
  dependency (consistent with the KDE/outlier/changepoint code from
  earlier phases).
- **Box-Cox λ is chosen by grid search minimizing the post-transform block
  test's slope** — the same criterion step 17 is actually judged on
  (`accepted` requires the slope to measurably improve), rather than a
  separate maximum-likelihood fit. λ=0 in that grid is exactly the plain
  log transform, so "log or Box-Cox" collapses into one procedure.
- **Seasonality mode (additive vs. multiplicative) is decided by comparing
  the coefficient of variation of block amplitudes against the
  coefficient of variation of block amplitude/level ratios** across N
  chronological blocks (default 3) — whichever view stays flatter as the
  level changes is the one that actually describes the series, matching
  the spec's own worked example (amplitude/level flat at ~0.18 while the
  absolute swing grows 18→41→68 ⇒ multiplicative). This is intentionally
  independent of step 17's block-variance-vs-mean regression.
- **Steps 14-18 are exposed per series** (`?series=<key>`, reusing Phase
  C's series-picker pattern) rather than computed for every series at
  once — consistent with how `/profile/target` already works, and it
  avoids materializing five statistics for every one of what can be
  thousands of series on a single page load.
- **Step 24 (the label → model-family shortlist) is explicitly out of
  scope.** The spec is direct about this ("two copies of the routing table
  will drift apart") — steps 14 and 18 emit diagnostic labels only; no
  routing decision is made anywhere in this codebase.
- **Steps 13-18 share one per-series "board" screen** (`Prepare · <series>`,
  a 2x3 grid of color-coded cards — amber for provenance still needing a
  decision, red for a target that keeps NaN, plain otherwise), matching
  the wireframe's actual interactive design more closely than an earlier
  draft that split provenance into its own separate screen ahead of a
  denser steps-14-18 page. A provenance pill click applies immediately
  (POST `/provenance`) and refreshes that series' steps 14-18 in place,
  since the resolved target changed under them — there's no separate bulk
  "apply" step to batch decisions across series.

### Phase E2 design decisions

- **[2026-09-17 fix] ETS's two variants are now gated independently, not
  nested.** The old code created the "seasonal" row only inside
  "nonseasonal, damped"'s `eligible` branch (`if p.n < 10: ... else: ...
  if p.m > 1: ...`). For `m >= 5` (`2m >= 10`) this was harmless — the
  nonseasonal floor is already the weaker one. But for small `m`, `2m`
  can be `<= 10`: a series with `n=9, m=4` genuinely satisfies seasonal
  ETS's own `n >= 2m = 8` requirement while failing nonseasonal's `n >=
  10` — under the old nesting, "seasonal" simply never appeared as a row
  at all (not even disqualified), silently dropping a valid candidate
  rather than just failing to explain one. Flattened so each variant's
  gate is evaluated on its own. Prophet's seasonal-component row got an
  analogous but lower-stakes fix: unlike ETS, Prophet's trend and
  component were never independently *fittable* (the component only ever
  modifies the same single Prophet call), so nesting there never hid a
  valid candidate — but it did mean a disqualified-overall Prophet showed
  no component-level row at all. Added one purely for transparency: "the
  model itself is disqualified, so its component was never independently
  evaluated."
- **[2026-09-17 fix] SARIMA's search must always include a nonzero
  seasonal term.** The AICc/AIC order search previously only excluded the
  single fully-zero order `(0,0,0)×(0,0,0,m)`; with `seasonal_strength`
  below "strong" (`D=0`), the free search could still land on `P=Q=0`,
  producing a SARIMA fit that's seasonally inert — mathematically a
  duplicate of what ARIMA's own search would find on the same data, just
  slower to compute and confusing to see as a separate row with a
  near-identical score. Now every candidate order must carry at least one
  of `P`, `Q`, or `D` nonzero, so SARIMA always answers a genuinely
  different question ("does adding seasonality help?") — if it loses to
  plain ARIMA, that's a real, informative result rather than a
  coincidental tie. A hard floor on `seasonal_strength` was considered and
  rejected: it would disqualify a candidate whose answer is already
  knowable without a floor at all.
- **[2026-09-17 fix] Two run-level warnings, not just rank boosts.**
  `observed_frac` and `structural_break` were previously only ever read by
  the step 20F soft-ranking score (a small boost for NaN-tolerant models
  or a break-aware model) — nothing surfaced them as a reason the whole
  table's numbers might be compromised. A series that's 60% recording
  outages could gate cleanly and produce a full eligible set scored
  entirely on the observed 40%, with nothing saying so. `EligibilityResult`
  now carries a `warnings: list[str]` (`_run_level_warnings`, disqualifies
  nothing) for `observed_frac < 0.90` (step 14's own low-confidence
  threshold, reused rather than re-defined) and `structural_break`
  (step 10's level-shift scan). Surfaced on both the eligibility screen
  and the step 30 results screen — the latter is exactly where a
  structural-break warning would have explained an otherwise-confusing
  "every model under-forecasts" table before anyone had to ask why.
- **`n_seasonalities` is fixed at 1.** Only the single configured seasonal
  period (`m`) is ever assessed anywhere in this pipeline (steps 5, 12, 18,
  now 19-20 too), so the spec's "n_seasonalities > 1 → Prophet ranks up"
  soft-ranking rule and Prophet's multi-seasonal component table never
  fire in this implementation — a documented scope limit, not a bug.
  Prophet's single seasonal component is still individually disabled (not
  the whole model) when train doesn't cover 2 full cycles of `m`, matching
  the spec's "component disabled, model still eligible" case.
- **`trend_strength`/`seasonal_strength` come from a from-scratch classical
  (centred moving-average) decomposition** using Hyndman's strength
  formulas (`strength = max(0, 1 - Var(remainder) / Var(component +
  remainder))`) — no statsmodels/scipy dependency, consistent with every
  other statistical primitive in this project (the t-distribution p-value,
  the KDE, the changepoint scan).
- **Structural-break detection reuses step 10's level-shift scan**
  (`profile.py`'s `_detect_level_shift`, the same scan Phase C's
  target-over-time chart already flags) rather than reimplementing CUSUM a
  second time — one definition of "structural break" across the whole app.
  It passes `m` through, so the seasonal profile is removed before the
  step is tested rather than left inflating the residual it has to clear.
- **`gap_pct` is deliberately a different number from `observed_frac`.**
  `observed_frac` (step 14) is train-only completeness — the leakage-safe
  stat every step 14-18 gate is built on. `gap_pct` here is completeness
  across the *whole* series (train + validation + test) — a broader,
  informational stat surfaced for context, never used in any hard
  blocker or ranking rule. They can legitimately disagree (e.g. a series
  whose most recent, held-out periods are more complete than its early
  train history).
- **Known-ahead exogenous classification is a column-name heuristic**
  (`eligibility.py`'s `classify_known_ahead_columns`), matching the
  `impute.py` convention of guessing column intent from its name rather
  than inspecting values — nothing in the uploaded file actually states
  whether a regressor's *future* values will be known at forecast time,
  only a human (or an upstream metadata contract this app doesn't have)
  does. Defaults to **not** known-ahead, per the spec's own examples
  (`temp_c`, `price`, `units history` all read "no" unless a human
  overrides it) — there's no per-column override UI for this in the first
  pass, only the name-based default.
- **`estimated_feature_count` uses fixed defaults** for `n_lags` (12),
  `n_windows`×`n_stats` (3×4), `n_calendar` (9), and `n_exog_lags` (3) —
  the exact numbers from the spec's own worked example (`12 + 12 + 9 + 2×4
  = 41`). This is explicitly "an estimate" per the wireframe's own
  labeling: the real feature count isn't known until step 23 builds the
  feature set (out of scope here), and this number only gates the
  Linear/Ridge/Lasso obs-to-feature ratio and the `estimated_feature_count`
  display, never anything downstream.
- **`detrending_mode` semantics match the spec exactly**: under `"auto"`
  (the default), the tree-trend hard blocker is unreachable by
  construction — a high-trend series gets the `"detrended"` variant
  automatically instead of being disqualified; only an explicit `"off"`
  can actually fire the blocker. `"forced"` always detrends regardless of
  measured trend strength. This is config, not a promise — it changes
  which variant of RandomForest/XGBoost is offered, never the pass/fail
  behaviour of any other model's gate.
- **Soft ranking (20F) is a deterministic, documented heuristic, not a
  validated ranking.** It never changes membership (an eligible/degraded
  row is never promoted to disqualified or vice versa by the score) — it
  only reorders eligible/degraded rows around a fixed base-priority list,
  with an ↑/↓ arrow shown only when a row's final rank differs from that
  baseline. Exactly matching the spec's own framing: Phase G's
  rolling-origin validation is the real arbiter of which model wins; this
  ranking exists so the eligibility screen isn't just an unordered set.
- **The eligibility screen (`Eligibility · <series>`) is Phase E/E2's own
  step (screen 13, between the steps-14-18 board and the final "Phase
  D/E/E2 complete" summary)**, matching the wireframe's card-1 interactive
  board closely: the header stat line, the blue dashed governing-principle
  callout, the color-coded model/variant table (blue eligible, amber
  degraded, gray disabled, red disqualified) with a per-row checkbox, a
  "Profile inputs" card, a "Thresholds" card with an inline "edit config"
  form, and a red terminal `no_model_eligible` banner when nothing
  survives. A checkbox toggle POSTs `/eligibility/select` immediately (no
  separate "save" step, matching how provenance/outlier decisions already
  work in Phase E) — the wireframe's single "Run both branches" button
  becomes "Run selected →", carrying forward exactly the checked rows.
  (Note: the RANK/arrow column shown here was later removed — see the
  next section.)
- **The RANK column and its ↑/↓ arrows were removed from the eligibility
  table** after user feedback that the number read as more authoritative
  than intended and the technical `reason` strings (obs-to-feature ratios,
  threshold arithmetic) weren't easy to parse at a glance. Every
  `ModelRow` now carries a `description` field — a plain-English
  restatement written alongside each `reason` branch in `eligibility.py`
  — which the frontend leads with; `reason`'s technical detail still shows
  as a small caption underneath for anyone who wants it. The backend still
  computes rank/score (harmless, possibly useful for a future UI), just no
  longer renders them.

### Phase F design decisions

- **"The current fold" is the single train/validation split from step
  12, not one of several rolling-origin CV folds.** This app has no
  Phase G (no model training/CV loop exists yet), so there is exactly one
  fold to fit a transformer on. Every fitted statistic (holiday calendar
  range, lag/window plan, detrend line, imputation medians, correlation
  pruning, selection ranking) is still computed on TRAIN rows only and
  applied forward onto validation rows — the leakage discipline is real,
  only the fold count is simplified. `X_train`/`X_validation` in the
  response are exactly step 27's two outputs for that one fold.
- **A real, new dependency: the `holidays` PyPI library**, the one
  exception to this project's "everything from scratch, no scipy/
  statsmodels" rule that's held since Phase A. Holiday calendars are data
  (a maintained, versioned table of dates per country/subdivision/year),
  not a statistic — there's no honest from-scratch substitute the way
  there is for a t-distribution p-value or a KDE. Detrending, by
  contrast, stays from-scratch (reuses `variance.py`'s OLS, not
  `statsmodels`) since fitting a line is exactly the kind of thing this
  project already implements directly.
- **The `should_detrend` guard is written out explicitly as `mode ==
  "forced" or (mode == "auto" and trend_strength > threshold)`, never
  `mode != None`** — the spec calls this out by name as a real bug class:
  `None` isn't one of the three defined `detrending_mode` states, so a
  `!= None` guard is always true and would strip a level from a
  perfectly flat series. `test_detrending_guard_is_not_mode_not_equal_none`
  in `test_features.py` is a direct regression test for this.
- **Detrending fits the trend line on the TRAIN prefix only, then
  evaluates it across train + validation.** `apply_detrending` takes the
  full (train + validation) series plus a `train_row_count`, and fits the
  from-scratch OLS on just the leading `train_row_count` rows — fitting
  on validation rows would leak the validation-period trend into a
  "historical" feature. `test_detrending_fits_on_train_prefix_only_not_validation`
  covers this with a series that's flat in train and shoots up in
  validation: the fitted slope stays ~0, and the un-modeled validation
  trend shows up as residual instead of being fit away.
- **Known-ahead exogenous features get their own recent-history lags
  (`col_lag_1/2/3`) in addition to the direct value.** The spec's example
  ("planned_promo + 3 lags") implies this without fully spelling out why:
  the direct value already answers "is there a promo at the forecast
  target," but recent lags answer "how has this variable been trending
  into this point," which is separate, genuinely useful signal a model
  can't reconstruct from the single future-known value alone.
- **Custom-pack events (Black Friday, Cyber Monday) require a US
  Thanksgiving anchor and are only generated when `country == "US"`.**
  They're derived by rule (day after / Monday after Thanksgiving) rather
  than a fixed date list, per the spec's own reasoning — but that rule
  needs *some* Thanksgiving date to anchor on, and only the US calendar
  in the `holidays` library reliably carries one under that exact name.
  Singles' Day (Nov 11) has no such dependency and is generated for every
  country. This is a real, visible trade-off (not a silent gap): the
  candidate list explicitly shows `is_black_friday / is_cyber_monday —
  skipped — country 'DE' has no Thanksgiving date to derive from` rather
  than omitting the row.
- **Named holiday flags are matched by an English-language hint list**
  (`NAMED_HOLIDAY_HINTS`) against whatever name string the `holidays`
  library returns for the selected country — which is that country's own
  language (`Neujahr`, not `New Year's Day`, for `DE`). This means named
  flags gracefully thin out for non-English-named calendars rather than
  erroring, but `n_holidays_in_period` (a pure count, language-independent)
  stays available everywhere the library supports. A locale-aware match
  would need the `language` parameter `holidays` exposes per-country and
  is out of scope here.
- **Step 26.4 is a fold-train-only Pearson-correlation-with-target filter,
  and is not described as anything else.** The spec names mutual
  information / model-based / permutation importance; this is none of
  those, and is weaker than all of them — it sees monotone linear
  association and misses everything non-linear.
  The original justification was "the spec's options need a fitted model
  and this app doesn't build one (no Phase G)". **That has expired** —
  Phase G fits models. The filter stayed for a different and still-valid
  reason: selection runs *before* the fit inside every fold, so a
  model-based ranking would need its own nested fit per fold per candidate
  set. Recorded here rather than quietly left, because a justification that
  has stopped being true is worse than none.
  `select_features`'s docstring says this explicitly, and it only kicks
  in as a hard cutoff once the survivor count exceeds `feature_budget`
  (default 40) — under budget, everything that survived pruning is kept.
- **Redundancy pruning (26.2) is genuinely model-family-dependent**: the
  linear family drops one of any pair with `|r| > 0.95`, matching the
  spec exactly; the tree family uses a much lighter `|r| > 0.995` bar
  ("lighter pruning is acceptable since trees tolerate correlated
  inputs"). This is why `get_features` is called once per family, not
  once per series — the two families can end up with genuinely different
  kept-feature counts and even different survivors from the same
  candidate pool, exactly as step 22's "one transformer per model family"
  says.
- **A VIF (Variance Inflation Factor) pass runs after pairwise-correlation
  pruning, linear family only.** Pairwise correlation only catches
  redundancy between two features at a time; it misses a feature that's a
  near-linear combination of *several* others even when no single pair
  crosses 0.95 (three rolling stats that jointly reconstruct a fourth, for
  instance). `compute_vif` fits each column against every other column via
  a from-scratch OLS (`numpy.linalg.lstsq` — no scipy/statsmodels, this
  project's standing convention) and reports `1 / (1 - R²)`; `prune_vif`
  iteratively drops the single highest-VIF column above the threshold
  (10, the conventional "high multicollinearity" cutoff — 5 is the
  stricter alternative), refitting after each drop since removing one
  column changes every remaining column's VIF. Tree family is skipped
  entirely: VIF is specifically about *coefficient* stability, which only
  applies to models that produce coefficients.
  `test_vif_catches_three_way_collinearity_pairwise_correlation_misses` in
  `test_features.py` is a direct worked example — two independent series
  `a`/`b` plus `c = a + b`, where every pairwise correlation stays under
  0.73 but `c`'s VIF comes back in the hundreds.
- **Rolling windows are derived from the seasonal period `m`**
  (`{max(2, m//2), m, 2m}`), not the spec's illustrative `7, 14, 28`
  defaults, which are specific to daily-cadence data with a weekly
  season. Tying window choice to the series' own detected `m` is the
  "frequency- and seasonality-dependent" option the spec explicitly
  offers as an alternative, and it's the one that generalises correctly
  across cadences (an hourly series with `m=24` gets windows sized around
  a day, not an arbitrary week/two-week/four-week set that means nothing
  for that cadence).
- **`residual_from_trend` is only ever generated for the tree family.**
  The spec's own framing ("this matters most for trees, which do not
  extrapolate a sustained trend") is treated literally as scope, not just
  motivation — the linear family's candidate list shows the row as
  `skipped — not applicable for the linear family` rather than silently
  omitting it, so the decision is visible, not just implied.
- **Step 27's "one transformer per family" metadata is returned as a
  preview, explicitly not a persisted production object.**
  `transformer_metadata` in the API response is labeled and structured
  exactly like the spec's persisted-metadata shape (`features,
  detrending_model, imputation, scaler, feature_selector,
  forecast_strategy, horizon, model_family, calendar_config`) so it's
  immediately recognisable as "what would ship," but nothing is actually
  written to disk or reused across requests — every `GET /features` call
  recomputes the whole fold from the current config. **[2026-09-18]** The
  object that *does* ship is built at step 34 and serialised at step 35,
  as `artifacts/preprocessing.json` inside the bundle — refit on full
  history, never carried over from a fold.

### Phase G design decisions

- **[2026-09-18] Steps 28-35 are implemented.** Steps 34-35 were the last
  gap and are now closed: the refit on full history, and the deployable
  zip bundle with its `inference.py`/`manifest.json`/checksums. The
  decisions that shaped them are below.
- **[step 34] The deployed model is trained on the test window too, and is
  therefore never scored.** Holding the test window out bought one honest
  number; once that number is taken, throwing the data away is pure loss.
  The consequence is stated on the screen rather than left implicit: the
  MASE beside each refitted row belongs to *the same configuration trained
  the same way on slightly less data*, not to the object being exported.
  This is also the strongest argument for the step 32 gate's margin — the
  thing the gate is really protecting is a model nobody will ever measure.
- **[step 34] Nothing is re-searched, and every checked row is refit — not
  only the winner.** The hyperparameters arrive verbatim from the stored
  step 32 table (`session["tune_results"]`, kept for exactly this reason).
  Re-running the search on more data can land on different orders than were
  validated, at which point the number the user saw no longer describes the
  object they downloaded. And refitting *later* is not equivalent either:
  the fold transformers are gone by then.
- **[step 34] The transformer is refit as a new object, never carried over
  from a fold.** A fold's transformer was fitted on a prefix of what this
  model trained on; shipping it would mean deploying a transform the model
  never saw. The refit goes through the app's own `_fit_one_model`, so
  there is no second fitting route that could drift from the validated one.
- **[step 34] Winsorisation bounds come from all of history here, and only
  here.** Everywhere else in Phase G the clip bounds are fitted on a
  window's train rows, because letting later rows set the clip applied to
  earlier ones is a leak. At the refit there are no later rows — every row
  is training data — so the honest bound is the one computed from all of
  them.
- **[step 34] `FoldTransformers` now freezes the detrending line too.**
  Found while tracing what a refit has to persist: `apply_detrending` fits
  on the leading `train_row_count` rows, and the recursive strategy grows
  that count by one *predicted* row per step — so the trend line was being
  re-fitted underneath the model, partly on its own output. Same class of
  defect as the frozen-medians fix, and the fix is the same shape.
- **[step 35] The estimator is pickled; everything this project fitted is
  not.** A pickle of one of our own dataclasses records `ingest.modeling.…`
  as its import path, so a bundle carrying one would load only inside the
  app that built it. The imputer fills, frozen medians, scaler, detrending
  line, transform parameters, clip bounds and selected columns therefore
  travel as **numbers** in `preprocessing.json` — which is also what spec
  35.3 asks for, and for the better reason: someone debugging a wrong
  forecast can read that the pipeline fills with median 42.0 instead of
  unpickling an object to find out. Croston/SBA, TSB and seasonal naive
  carry no pickle at all, because they *are* parameter sets.
- **[step 35] The feature-construction code is vendored, not
  reimplemented.** An ML bundle has to rebuild its feature matrix exactly.
  A second implementation of lag plans, rolling windows, holiday flags,
  pruning and scaling inside `inference.py` would diverge from the real one
  the first time either changed, and the divergence would be silent. The
  bundle ships the actual modules (`freq`, `profile`, `variance`, `impute`,
  `features`, `modeling`, `refit`) under `pipeline/`, checksummed.
- **[step 35] The direct strategy has one transformer PER HORIZON STEP.**
  Caught by the bundle's own self-check, not by review: step *i* trains on
  lag ≥ *i* features, so its structural-lag cut, candidate columns,
  surviving columns after pruning, frozen medians and scaler all differ
  from step 1's. Serialising step 1's and reusing it for the rest produced
  a forecast that was **exact at h=1 and an order of magnitude out by
  h=2** — 300.9 where the app said 300.9, then 2,780 where it said 328.7.
  Plausible enough at a glance to ship. `preprocessing.json` now carries
  `transformer.by_step`.
- **[step 35] Each bundle carries the training series, so it verifies
  itself before you trust it.** `--mode frozen` against
  `data/training_history.csv` must reproduce `tests/reference_forecast.csv`;
  the script prints `self_check=ok` when it does. The spec's
  `sample_input.csv` is kept as the five-row *schema* example it was always
  meant to be.
- **[step 35] Two refusals the script makes loudly.** It will not run on a
  cadence that disagrees with the manifest (a monthly file fed to a daily
  model produces a forecast, and it is nonsense), and it will not run on
  less history than the model's features reach back over — a five-row file
  fills every lag from the frozen medians and returns a perfectly plausible
  forecast built on nothing, which is a worse failure than an error because
  nothing about it looks wrong. `preprocessing.json` carries
  `min_history_rows`, derived from the model's own lag plan.
- **[2026-09-20] How you supply the forecast periods' inputs, and two
  bugs found answering that.** The input to a bundle is the *history*,
  not "the next row": `inference.py` reads the series, takes the last
  observation as the origin, and forecasts `horizon` periods past it.
  Known-ahead regressor values for those periods are supplied as trailing
  rows with the target left blank — a date, its regressors, no value.
  Neither half of that worked:
  1. Trailing blank rows were treated as *history*, so the origin moved
     forward by however many were supplied and the forecast covered the
     wrong dates. Verified: three blank rows shifted a 02-25→02-27
     forecast to 02-28→03-01, reporting `self_check=ok`.
  2. They were never blank by the time anything looked. Inference grouped
     by timestamp unconditionally, and `groupby.sum()` turns an all-missing
     group into `0.0` — so a blank row became an observation of zero.
     Training only aggregates when timestamps are genuinely duplicated
     (`resolve_duplicates` returns early otherwise), so this was inference
     inventing data the pipeline never would.

  Both fixed, and the known-ahead values are now actually read: on a
  series built with a +30 promo effect, supplying `promo_flag=True` for
  the forecast periods lifts the forecast by ~31 where it previously did
  nothing at all. `min_history_rows`, the cadence and the column contract
  are all in `artifacts/preprocessing.json`.
- **[known-ahead classification] `is_promo` and `is_holiday` are not
  recognised.** The hint match is word-boundary-anchored to stop
  `holiday_flag` matching the `lag` hint, but `\b` does not fire between
  an underscore and a letter, so a leading `is_`/`has_` hides the hint:
  `promo_flag` and `holiday` classify as known-ahead, `is_promo` and
  `is_holiday` do not. Not yet fixed — it silently downgrades a genuinely
  known-ahead column to an ordinary regressor, which means the bundle
  stops asking for its future values.
- **[2026-09-20 fix] Status pollers leaked, and the browser ran out of
  sockets.** Reported as `net::ERR_NO_BUFFER_SPACE` in the console. Each
  of the three status pollers (`fit`, `tune`, `refit`) is a
  self-rescheduling `setTimeout` chain with no stored handle, so nothing
  could ever stop one. Starting a run twice — a double-click, or Back
  then retry — left the first chain polling forever alongside the second.
  Measured in Chromium, restarting the fit four times:

  | starts | before | after |
  |---|---|---|
  | 1 | 0.67 req/s | 0.67 req/s |
  | 2 | 1.33 | 0.67 |
  | 3 | 2.00 | 0.67 |
  | 4 | 2.67 | 0.67 |

  Exactly linear: one permanent extra request stream per restart. Over a
  long fit that is thousands of sockets. A generation counter now retires
  superseded chains — a tick whose generation is stale simply stops.

  Two contributing causes, both mine: the `to-refit` and `to-export`
  buttons were added without the `state.busy` guard every other
  long-running button has, so they were double-clickable; and
  `/bundles/manifest` re-pickles every estimator to answer, which the
  export screen now caches per series instead of rebuilding on each
  visit.
- **[2026-09-20 fix] The step 31 cost box understated RandomForest by
  60x.** Found chasing where the buffer-space error happened: during
  RandomForest tuning. Scoring one trial on one fold is not one
  training -- it is a rolling-origin walk over that fold's validation
  window, refitting at every origin, with the direct strategy training
  `h` models at each. The label counted `trials x folds x h` and missed
  the walk entirely. Measured on 600 rows at h=1:

  | | |
  |---|---|
  | screen said | 20 x 3 x 1 = **60 model fits** |
  | actually ran | 20 x 3 x 60 origins = **3,600 fits, ~30 min** |

  One trial trained **180** RandomForests, not 3. Worse, 60 sits below
  the 3,000 threshold that triggers the "a search this size will stop
  early" warning, so the one guard against this said nothing at all. The
  label now multiplies by `ceil(eval/h)` origins, shows that term
  explicitly, and warns above 1,000. A test counts the real estimator
  constructions in one trial and asserts the formula matches.

  This is the same class of error as the earlier "off by a factor of h"
  fix in this file, which corrected the horizon multiplier and left the
  origins uncounted.
- **[2026-09-20 fix] One dropped poll used to abandon a running job.**
  The other half of the RandomForest incident: the UI showed a red
  "Failed to fetch · dismiss". Every poller's catch set `fatalError`,
  cleared `busy` and returned **without rescheduling**, so a single
  transient failure — a blip, a sleeping laptop, a socket the browser
  could not allocate — permanently stopped tracking a job that was still
  running happily on the server. On a half-hour tune the work finishes
  and the answer is simply unreachable.

  Reproduced by aborting `/fit/status` mid-run in Chromium. At HEAD the
  red banner appeared and stayed even after the network was restored,
  because the chain was dead. Polling now retries with exponential
  backoff (1.5s doubling to a 30s cap, 8 attempts ≈ 2 minutes of
  outage), shows a *warning* that says the run is still going, and
  clears itself on recovery — verified: banner appeared at 2/8, 3/8, 4/8
  during the cut and vanished once requests flowed again, with polling
  continuing to the end of the session. If it does exhaust the retries
  the job id is kept and the banner offers **Reconnect**, because the
  job outlives the page's attention.
- **[step 35] One zip per configuration, never a shared folder.** Two
  models can need incompatible library versions — which is precisely why
  they cannot share a directory — and a user handed two models in one
  archive will mix the artifacts, silently, because mismatched
  preprocessing still produces numbers. A multi-select download yields a
  folder of independently runnable zips plus `comparison.csv`.
- **[step 35] The bundle replays step 8's reindexing, not just step 7's
  aggregation.** Cleaning puts a regular series back on its full calendar
  grid, so a missing period is a row with a missing value rather than an
  absent row. Without that, a supplied file with a dropped day hands the
  model a series with the slot *deleted*, which rotates every lag and
  every seasonal phase after it — the same defect the seasonal-naive
  `dropna()` fix cured inside the app, arriving from the outside.
  `schema.reindex_to_grid` carries whether the app did it.
- **[step 32→33] "No model helped" is no longer a dead end.** The step 32
  rule has always been *offer the benchmark and raise an alert*; the
  screen said "the benchmark is what to use" and then offered nothing
  downloadable. The benchmark is now a selectable row when — and only
  when — every candidate lost to it, and `_default_download_pick` pre-ticks
  it. It is never selectable otherwise: MASE is defined against it, so it
  is a fallback, not a candidate.
- **[2026-09-19] The rolling walk selects its model STRUCTURE once per
  window, not once per origin.** Reported as "ARIMA is slow at h=1 when
  every day is scored", and h=1 genuinely is the expensive case —
  `ceil(eval_size/h)` is 60 origins at h=1 against 20 at h=3. But most of
  the cost was not the origins, it was that ARIMA re-ran its whole AIC
  order search at each one (8-9 candidate fits) and SARIMA re-ran its
  3x3x2x2 search. Measured on 1,245 rows, one 60-origin test window:

  | model | before | after |
  |---|---|---|
  | ARIMA | 52.5s | 21.6s |
  | SARIMA | 795.3s | 65.8s |
  | ETS | 24.1s | 2.2s |

  **14.5 minutes to 1.5.** The order/configuration is now chosen at the
  first origin and reused; the coefficients are still re-estimated at
  every origin, so the walk is unchanged as a measurement. MASE moved by
  at most 0.25% (ARIMA's was identical to four decimals) and every label
  was the same, because the search was mostly re-deriving the answer it
  already had.

  Speed is the smaller half of the argument. A walk that re-picks its
  order sixty times is not one model being measured, and three things
  already assumed it was one: the step 30 row prints a single label, the
  prediction interval is sized once on the fixed-model argument, and the
  step 35 bundle ships exactly one order — so the evaluation now measures
  the object that actually gets deployed. Fixed per *window*, so a fold
  and the test window still choose independently.
- **[2026-09-19 fix] The step 32 TEST MASE column was never actually
  scaled, and the eligibility floor was wrong because of it.** Asked
  whether the TEST column followed the normalized or the standard
  convention; the answer turned out to be "the standard one, while
  claiming and printing the other". `bench_mase` was read *after*
  `bench_test["mase"]` had been overwritten with the display value 1.0, so
  the scaling reduced to `raw / 1.0` — every row published its raw,
  train-referenced MASE while the benchmark row beside it printed a
  fabricated 1.00. Step 30 was correct all along, so the two screens
  disagreed about what 1.00 meant.

  The consequential half is the hard floor. `loses_to_benchmark` has a
  long docstring explaining why comparing against a literal 1.0 is wrong
  ("would disqualify models that beat the benchmark outright") and then
  only ever received 1.0. On a series where seasonal naive forecasts
  badly its own MASE sits well above 1, and a model scoring 2.62 against
  a benchmark scoring 2.75 was marked *not eligible — loses to Seasonal
  Naive* while beating it on MAE, RMSE and MAPE. The real score is now
  captured before the display value overwrites it.
- **[2026-09-19] VAL and TEST MASE now share one scale.** Same root
  confusion, other half of the table: VAL came from `_score_on_folds`
  train-referenced while TEST was benchmark-referenced, under two
  headings that read as one metric — so part of every VAL→TEST gap was
  just the divisor changing rather than the model degrading. The
  benchmark is now scored once on the same validation folds (one
  seasonal-naive pass, the cheapest model on the table) and both columns
  are divided by their own window's benchmark. 1.00 means the benchmark
  in both. Raw figures stay available as `raw_mase`/`raw_val_mase`, and
  the tuner and the promotion gate still adjudicate on raw values — a
  common positive divisor leaves ordering and multiplicative margins
  untouched, so no promotion decision changes.
- **[step 31] The base configuration is always trial 0.** This is what
  makes the step 32 adjudication mean anything: because the base config is
  inside the search space, `best_score` can never be worse than
  `base_score`, so a tuned model that then loses on the test window is
  unambiguous evidence of overfitting rather than of a badly specified
  search. Enforced structurally in `tune_model` rather than left as a
  convention, and covered by a test that asserts it across random seeds.
- **[step 31] The search spaces contain no structural knob.** Lag set,
  window sizes, seasonal period, transform and detrending choice all
  change *what data the model sees* rather than *how it fits*; they were
  decided in Phases E/F on training data, and moving them into a tuner
  turns a bounded search into an unbounded one that will overfit any
  validation scheme. There's a test that draws from every family's space
  and asserts none of those names ever appears.
- **[2026-09-17 fix] Winsorisation clip bounds now come from train rows
  only.** `_apply_column_winsorization`'s docstring had always said a
  confirmed error is "clipped to that column's train 1st/99th
  percentile", but `winsorize_confirmed_errors` computed its quantiles
  from whatever series it was handed — and Phase G hands it the full
  train+validation+test window. So held-out data was deciding where the
  clip landed. Third instance of the same pattern this session, after the
  `clean_features` median and the step 30 caveat: a docstring asserting
  train-only while the code used the whole frame. `bounds_from` is now an
  explicit parameter, separate from the series being clipped, because the
  two really are different windows — clipping the later rows is correct,
  letting them set the threshold is not. Demonstrated: with a train
  window around 10-60 and a test window around 5000, a confirmed error of
  500 in the train window survived untouched under the leak (the test
  scale swallowed it) and is correctly clipped once bounds are train-only.
  The one caller that already passed train-only rows (`_train_column_series`)
  is unaffected.
- **[2026-09-17] Search method and time limit are user choices.** Prompted
  by a report that the search "takes a lot of time because it's grid
  search" — it wasn't: XGBoost was already random search (`rng.choice`,
  `rng.uniform`, `rng.integers`), so grid-vs-random was never the cause.
  The real cause was the 600s cap being too tight for the direct
  strategy's per-horizon-step cost. Both are now selectable on the step 30
  screen:
  - **`method`: random (default) or grid.** Grid enumerates
    `GRID_SPACES`' full cartesian product and is the *slower* option, not
    the faster one — its cost is the product of its axes (XGBoost: 97
    combinations against random's 30). It's offered because exhaustive and
    reproducible is sometimes what you want, especially on the small
    spaces (Croston's single alpha, TSB's alpha×beta). The grids are
    deliberately coarser than the random spaces for exactly that reason.
    Two invariants carry over: the base config is still trial 0, and a
    grid is **never truncated to `MAX_TRIALS`** — running 30 of 97
    combinations would be a grid search in name only — so its size is its
    budget and the cost box says so before the run. Early stopping is
    disabled for grid, since a partial grid with no record of what was
    skipped is worse than either a full grid or an honest random search.
  - **`timeout_s`, including no limit at all.** This is a background job,
    so a long search is a legitimate choice. The cost box is what makes it
    an informed one.

  One correction made at the same time: the truncation banner claimed the
  recursive strategy "trains one model instead", implying a large saving.
  Measured, it's only about **1.6x** — recursive still rebuilds features
  once per step and that dominates, not model training. The banner now
  says so and points at the time limit as the larger lever.
- **[step 31] Tuning scores on the validation folds only, and skips
  interval computation.** `tune_model` is handed a `score_fn` and never
  sees the test window at all — that separation is the whole reason step
  32 can adjudicate. It uses the most recent 3 folds (the spec's
  `inner_folds 3`), and passes `with_intervals=False` into the ML fitters:
  ranking is on MASE, which reads only the point forecast, while the
  interval costs a `TimeSeriesSplit` residual CV *per horizon step*.
  Leaving that on would have made a 30-trial XGBoost search roughly an
  order of magnitude slower for a number nothing reads.
- **[2026-09-17 fix] A truncated search says so, and the cost estimate
  counts model fits rather than trials.** A real run came back
  `TRIALS 2/2` against a 30-trial budget with nothing on screen
  explaining it. `tune_model` had recorded `stopped_reason` ("timeout
  after 600s") since it was written, but nothing rendered it — the same
  blind spot as the silently-degraded ETS variant earlier. The step 31
  table now prints the stop reason, shows `2/2 of 30` rather than a bare
  `2/2`, and raises a banner saying a search that saw 2 of 30 draws makes
  "tuned beat base on validation" weak evidence. The root cause gets
  named too: under the **direct** strategy each ML trial trains one model
  *per horizon step*, so with `h=170` a single trial is ~510 XGBoost
  trainings and the time budget is gone in two. The step 30 cost box was
  understating exactly this — it multiplied trials × folds and called the
  product "fits", off by a factor of `h` for direct-strategy ML. It now
  multiplies by the horizon for those families (the same 30×3 reads as
  **15,300 model fits**, with a warning when the total will clearly
  exhaust the budget) so the cost is visible before the run, not inferred
  from a truncated result afterwards.
- **[2026-09-17 fix] Three NaN-handling defects, found while tracing what a
  step 34 refit would have to redo.** Worth stating the surrounding fact
  first: **the step 15/16 imputation plans are computed for display only
  and never applied** to the data models fit on. Step 13's provenance fill
  *is* applied (`_resolved_target`: structural-zero gaps become 0,
  recording outages and the ambiguous default stay NaN), so NaN reaches
  the fitters, where the policy was implicit and inconsistent — `dropna()`
  for ETS/ARIMA/SARIMA/seasonal-naive, `fillna(0)` for Croston/TSB,
  median-impute for ML features. Fixed the three that were outright wrong:
  1. **Seasonal naive rotated its forecast around a gap.** `dropna()`
     deletes the slot rather than holding it open, so the "last m" window
     slides back. Demonstrated on a clean Mon-Sun series: with the final
     three days missing it predicted `[Thu, Fri, Sat, Sun, Mon, Tue, Wed]`
     — Thursday's level applied to Monday. It now keeps positions and
     fills a missing slot from the same phase one cycle back (the previous
     Monday for a missing Monday), which is what seasonal naive means.
     This one had real blast radius: seasonal naive is the benchmark every
     MASE and skill score is measured against.
  2. **A single NaN voided every MASE in the fold.** `in_sample_mae_naive`
     returned NaN, so `mase()` returned None for *every* model in that
     fold and the fold dropped out of the aggregate with nothing saying
     so. Now skips the pairs that span a gap (`nanmean`) and returns NaN
     only when nothing is comparable.
  3. **`clean_features` imputed from future rows.** Its docstring promised
     a "train-median" but the median was taken over the whole frame,
     forecast rows included — so a future value could set the fill for a
     training row. It now takes `train_row_count` and uses those rows only.

- **[2026-09-17 fix] …and the step 19/20 feature-inventory screen was the
  one caller still not passing it.** `clean_features` grew a
  `train_row_count` argument in the fix above, and the fitting path
  (`modeling.py:_build_ml_features`) passed it from the start, so no model
  score was ever affected. But `app.py`'s Phase F screen — the one headed
  "Features — fit on train only" — omitted it, so the imputation median it
  displayed was taken over the whole frame while the pruning and selection
  shown beside it were correctly train-only. A screen making a claim its
  own code didn't honour for one of the three statistics on it. Now passes
  `train_row_count`, so the displayed transformer metadata matches both
  its label and what fitting actually does.

- **[2026-09-18 fix] The z-score scaler the screen claimed existed now
  exists.** `transformer_metadata` reported `"scaler": "z-score,
  fit-in-fold"` for the linear family while no scaling code existed
  anywhere in the fitting path -- `model.fit(X_train.to_numpy(), ...)` took
  raw features. The claim read like documentation of something real, which
  is the hardest kind of wrong thing to notice. This mattered rather than
  being cosmetic: the linear estimator is `Ridge(alpha=1.0)`, and L2 is
  scale dependent, so a feature in tens of thousands was effectively
  unregularised while one on 0-1 was crushed -- the penalty was
  distributed by accident of units. `_fit_feature_scaler` now takes
  per-column mean/std from the window's train rows only and
  `_apply_feature_scaler` transforms the prediction row without ever
  refitting on it. Trees are deliberately excluded (invariant to monotone
  rescaling, so it would cost runtime and change nothing), and the metadata
  now carries the actual fitted numbers rather than a description.
  Measured on a 400-day series with a regressor at 50,000x the others:
  direct Linear MASE 1.4881 -> 1.5109, RandomForest unchanged at 1.0608.
- **[2026-09-18 fix] The recursive strategy was feeding models columns
  they were never fit on.** `fit_forecast_ml_recursive` fits ONE model, then
  rebuilds features each step on a window that grows by one *predicted*
  row. Re-running prune/select on that growing window can land on a
  different column set, and it was handed straight to `.predict`. The guard
  meant to catch this compared `X_pred.columns` to `X_t.columns` -- both
  from the same call, so always equal, so it never fired once. Outcome
  depended on luck: sometimes `ValueError: X has 18 features, but Ridge is
  expecting 20` (swallowed by the caller's broad `except`, model silently
  absent from the results table), sometimes a mismatched-but-same-width
  matrix producing numbers. The training call's selection is now passed
  back in via `force_features` and reused verbatim, and the guard compares
  against the columns the model was actually fit on. Blast radius was
  severe where it landed: recursive Linear MASE went from
  **48,529,333,396 to 17.10** on the verification series; recursive
  RandomForest 1.0779 -> 1.1263 (trees were affected too -- this is not a
  scaler effect, they have no scaler).

- **[2026-09-18 fix] Winsorisation bounds are now refit per fold.**
  `_pre_test_series_data` used to clip once, with bounds from the step-12
  train window, and Phase G then carved every fold out of the
  already-clipped series. Fold 1 trains on a prefix of what fold 5 trains
  on, so rows that are fold 1's *validation* were helping set the clip
  applied inside fold 1's training data. The series is now handed to
  Phase G unclipped along with the confirmed-error positions
  (`_winsorize_indices`), and `_winsorized_for_window` re-derives the
  1st/99th percentile from each window's own train rows -- per fold at
  steps 30/31, and from all pre-test rows at step 32. Later rows are still
  clipped; they just no longer say where the clip lands. Narrow in
  practice (it only bites once a point has actually been confirmed as an
  error), but it is the same class of leak as fitting a scaler on
  everything, and the code had no business making an exception for it.

- **[2026-09-18] The step 15 imputation plans are applied now, not just
  drawn.** They had been computed, returned as JSON, rendered, and
  dropped: `plan_*_feature_imputation` produced a `strategy` *and* a
  `fill_value`, and nothing anywhere consumed `fill_value`. The reason was
  structural rather than considered -- steps 15 and 17 are GET-only
  diagnostics, while every earlier-phase decision that reaches the fitters
  (provenance, outlier treatment, eligibility selection) got there by
  being POSTed into the session first. No click meant no POST meant no
  wire.
  `fit_feature_imputer` / `apply_feature_imputer` close that: fitted on
  the window's train rows, applied to the whole window, never refitted on
  a later row. Mean for roughly symmetric numerics, median for skewed,
  mode for booleans/categoricals, `False` for event-flag-named booleans
  (the naming rule survives the wiring: "no record" of a promo means it
  did not happen, not "whatever was most common"). Columns the planner
  declines to fill -- too sparse, or nothing observed in train -- stay
  NaN, because a fabricated value is worse than a missing one the
  downstream code can see.
  Two details worth recording. A bool column holding a NaN comes back from
  pandas as `object` dtype, which routed it to the *categorical* planner
  and filled it with the string `"True"`, silently turning a boolean
  feature into a text one; `_is_boolean_like` checks the observed values,
  not the dtype. And `transformer_metadata["imputation"]` now separates
  two layers that were conflated under one key: the plans applied to raw
  regressor columns, and the median fill `clean_features` applies to
  engineered features whose leading rows are structurally missing.
  Live-verified: on a 320-day series with post-train values of 9999,
  `temperature` fills with 16.3512 -- the train-only mean -- against a
  whole-column mean of 373.716.
  Still absent, and deliberately out of scope here: any UI control that
  lets a user override the chosen strategy. The recommendation is applied;
  it is not yet a decision anyone can record.

- **[2026-09-18] Step 17's variance-stabilising transform is applied end to
  end.** Like step 15 it was computed, displayed and dropped -- and the
  giveaway was `retransform_mean_boxcox`, the bias-corrected *inverse*,
  fully implemented and tested since Phase E and never called outside
  tests. Nobody writes an inverse transform without intending to apply the
  forward one.
  `_fit_one_model` is now a wrapper: it refits the spec on THIS window's
  train rows (`fit_transform_spec` -- never carried across folds, or a
  later fold's rows would pick the transform an earlier fold is fitted
  under), fits in transformed space, and returns original units. The mean
  gets the retransformation correction, the interval bounds get the naive
  inverse only (quantiles survive any monotone transform; the mean does
  not). Everything outside the wrapper still sees original units, so no
  metric needed changing. Out-of-domain values become NaN rather than
  -inf, since the fitters already carry missing observations and one
  infinity poisons every statistic downstream.
  **Seasonal Naive is deliberately excluded.** It predicts a past value,
  so transform-then-naively-invert returns exactly what it would have
  returned anyway, while the mean correction would push it off that value
  for nothing -- and it is the denominator every MASE and skill score is
  measured against.
  `sigma^2` for the correction comes from the model's own interval,
  `((upper - lower) / (2 * 1.96))^2`, which already widens with the
  horizon. When the caller skipped intervals (step 31 ranks on MASE and
  does not pay for the interval CV) it falls back to half the variance of
  the transformed series' one-step differences -- a one-step quantity on an
  h-step forecast, so it understates, pulling the correction toward the
  median rather than overshooting.
  **The trade-off is real and measured**, over four seeds of a 420-day
  series with multiplicative noise on an exponential level (nominal
  coverage 0.95):

  | model | MASE auto | MASE off | cov auto | cov off |
  |---|---|---|---|---|
  | ETS | 2.0461 | 1.9453 | 0.958 | 0.688 |
  | ARIMA | 2.3147 | 2.3561 | 0.979 | 0.729 |
  | SARIMA | 2.0494 | 1.9522 | 0.958 | 0.646 |
  | XGBoost | 1.1515 | 0.8029 | 1.000 | 0.958 |

  Interval calibration is transformed: the classical models were producing
  95% intervals that actually covered 65-73% of the truth, and land at
  0.958-0.979 with the transform on. MASE goes the other way, mildly for
  the classical families and sharply for XGBoost. That is not a bug in the
  correction -- a bias-corrected mean sits deliberately above the median
  under a right-skewed back-transform, and MASE is an absolute-error
  metric, so improving the mean estimate can worsen it. It is a genuine
  statistical trade-off between a calibrated interval and a median-oriented
  point score.
  Default is `transform_mode: "auto"` (apply whenever step 17's own block
  test accepts, i.e. a measurable improvement in variance stability on
  train). `"off"` restores the previous numbers exactly, per series, via
  `POST /features/config`. There is no `"forced"`: a transform the block
  test rejected is one that did not help, and forcing it is not a choice
  worth offering. Because MASE is what the step 32 gate promotes on,
  anyone optimising MASE specifically should consider `"off"`.
  `GET /variance` now also returns `transform_mode` and `will_be_applied`,
  so the screen says which of the two it is describing.

- **[2026-09-18] Both of those recommendations are now user-controllable,
  and this reverses a call I made a day earlier.** The transform shipped
  with `TRANSFORM_MODES = ("auto", "off")` and a comment arguing there was
  no case for a forced mode ("a transform the block test rejected is one
  that did not help"). That reasoning holds for the *default*; it does not
  hold as a reason to withhold the option. Three modes now:

  | mode | behaviour |
  |---|---|
  | `auto` (default) | apply when step 17's block test accepts it |
  | `on` | apply wherever it is mathematically possible — no detected level dependence required, and intermittent series included, where `auto` skips the test as uninformative |
  | `off` | every model stays on the original scale |

  `on` still declines for a series with negative values: log/Box-Cox have
  no answer there, and a forced mode is a request, not a licence to return
  NaN for every row. `TRANSFORM_MODES` lives in `ingest.variance` so the
  fitter and the API cannot drift apart, and `GET /variance` returns
  `forced_spec` so the card can name the transform `on` would use before
  it is picked.

  **Step 15 gets a per-column strategy picker.** `POST
  /missing-observations` records `{series, column, strategy}` into
  `session["imputation_decisions"]` — the POST endpoint that never existed,
  which is precisely why nothing was wired in the first place. Offered per
  kind: numeric `mean|median|zero|leave_missing`, categorical
  `mode|unknown_category|leave_missing`, boolean
  `mode|false_default|leave_missing`, datetime `ffill_in_group|retain_nat`.
  Two properties worth keeping:
  - **Only the strategy is stored, never a fill value.** The number is
    recomputed from whichever window is being fitted, so picking "median"
    picks the statistic. Storing 11.4 would have re-introduced exactly the
    leak the per-window refit exists to prevent.
  - **`leave_missing` is a first-class option.** Declining to impute is a
    choice, not the absence of one, and it is the only honest answer for a
    column too sparse to fit a statistic from.
  Clicking the pill already in force clears the override and hands the
  column back to the planner, so there is always a way back to the
  recommendation; the reason cell then says what the recommendation was.
  An override naming a strategy that does not exist for that column's kind
  is ignored rather than applied.
  Both verified in a real browser (Playwright, Chromium): 11 pills render
  across three regressors; `temperature` moves mean -> median -> back to
  mean on a second click; all three transform modes persist and the card's
  APPLIED/NOT APPLIED line tracks them, including "forced — the block test
  did not accept it" on a flat-variance series.

- **[2026-09-18 fix] The step 12 horizon stepper said "months" for every
  cadence.** `h` is a count of PERIODS and always has been -- the backend
  slices `unique_periods[-h]` and `unique_periods[-2*h]`, with no calendar
  arithmetic anywhere -- but the label was the literal string
  `${state.splitHorizon} months`. On a daily series h=1 is a **one-day**
  horizon reading as "1 months".
  The arithmetic was never wrong, which is what made it hard to see: with
  h=1 on a 1,245-row daily series the split comes out train 1,243 /
  validation 1 / test 1, gate `max(5*1, 3*7, 30) = 30`, and
  `train.max < validation.min < test.min` holds. Every number is
  self-consistent; only the unit on the dial was a lie. The cost lands
  downstream instead: a one-row test window makes `coverage_95` either 0.0
  or 1.0, MASE a single squared error, and the rolling folds step back one
  period at a time.
  `horizonUnitLabel()` now reads `state.frequency.label` (already held from
  step 8's cadence detection) and renders hour/day/week/month/quarter/year,
  singular or plural, falling back to "period(s)" when the cadence is
  unknown. Verified in Chromium on a business-daily series: h=1 -> "1 day"
  (train 1,243 / val 1 / test 1, gate 30, reproducing the reported case
  exactly), h=3 -> "3 days", h=21 -> "21 days" (train 1,203 / val 21 /
  test 21, gate 105).

- **[2026-09-18] The evaluation window is no longer tied to `h`, and the
  split has two boundaries instead of three.** `test_size = h` with no
  floor meant h=1 produced a one-row test set, and every metric downstream
  was computed from a single observation: `coverage_95` can only be 0.0 or
  1.0, `r2_oos` returns None (no variance in a one-point baseline; -11.5
  measured on two points), and a model comparison is decided by which model
  was luckier on one day.
  Two settings that were collapsed into one are now separate: **`h` is how
  far ahead each forecast reaches; `eval_size` is how many forecasts get
  scored.** `min_eval_points(m) = max(60, 8m)`, `eval_size = max(h,
  min_eval_points)`, and the size gate becomes
  `n >= max(5h, 3m, min_eval_points)` so an unscoreable split is caught at
  ingestion rather than at step 12.
  Below the floor the split **raises `SplitTooSmall`** rather than
  shrinking: a split that cannot be scored is not a smaller experiment, it
  is no experiment. Registered as a Flask `errorhandler` rather than
  wrapped around each of the nine `_compute_split` call sites, so no
  endpoint can forget it and return a 500.
  The fixed `validation` label is gone. There was never a static validation
  block in a rolling-origin design -- validation scores come from folds cut
  inside the pre-test region at run time, so rendering one was a fiction,
  and at h=1 a one-row fiction. `labels` is now `train | test`, and
  `SplitResult` carries `fold_plan` so the screen shows what actually
  happens. On the reported 1,245-row series at h=1:

  ```
  gate n >= max(5h, 3m, 60) = max(5, 21, 60) = 60
  train 1,185   2007-04-23 -> 2011-11-04
  test     60   2011-11-07 -> 2012-01-27
  folds  4 x 60, rolling origin, cut from the 1,185 rows before test
    fold 1  train   945 -> validate 60
    fold 2  train 1,005 -> validate 60
    fold 3  train 1,065 -> validate 60
    fold 4  train 1,125 -> validate 60
  ```

  The old three-window table showed `validation: 1 row` and hid the fact
  that there was enough history for four folds of sixty.
- **[2026-09-18] Horizon units are measured from the file, not looked up.**
  `freq.py` gained `horizon_to_periods(count, unit, timestamps, cadence)`.
  The conversion table a review proposed keyed on a `business_daily`
  cadence, and **this detector cannot produce that label**: `CADENCE_BUCKETS`
  emits only hourly/daily/weekly/monthly/quarterly/yearly plus
  irregular/unknown, and a business-daily file classifies as `daily`
  (measured `agreement=0.800` against `1.000` for calendar-daily, because
  its Fri->Mon jumps bucket as weekly). A table keyed on `business_daily`
  would never match and would silently use 30 rows per month where 21 is
  right.
  So the rate is counted from the timestamps instead:
  `len(ts) * unit_days / span_days`. Measured: calendar-daily 30 rows per
  month, business-daily **22**, monthly 1. That is also correct for a file
  with public holidays or a seasonal shutdown, where neither table entry
  would have been. The nominal table survives only as a fallback for a span
  shorter than the unit being asked for.
  `units_for_cadence` returns the units a cadence can honour, and an empty
  list for irregular/unknown -- offering "days" on monthly data is a promise
  the pipeline cannot keep.
- **[2026-09-18] Known gap: `gap_pct` and `observed_frac` cannot see a
  missing date.** Both measure NaN among rows that EXIST --
  `observed_frac = n_obs / len(train_target)` (`intermittency.py:162`) and
  `gap_pct = 1 - notna/total` over present rows (`app.py`). A date with no
  row at all is invisible to both, so a series whose calendar has holes
  reports as complete. The signal that does catch it is `CadenceInfo.
  agreement`, already computed and already rendered on the step 8 card, and
  already routing `agreement < 0.90` to the irregular branch. A dedicated
  calendar-coverage metric is still outstanding.

- **[2026-09-18] The evaluation window is walked, not forecast in one
  shot.** With the floor in force, asking a fitter for one `eval_size`-step
  forecast meant a 60-step-ahead forecast wearing a next-day label at h=1 --
  the same conflation the floor was added to remove. `_rolling_origin_forecast`
  now steps the origin across the window, forecasting h at a time.
  **Origins are non-overlapping**: origin 0 predicts rows 1..h, origin h
  predicts h+1..2h. Independent errors, honest variance, and
  `ceil(eval_size/h)` fits rather than one per row. At h=1 over 60 rows that
  is 60 next-day forecasts; at h=30 it is 2. The history fed to each origin
  is the **actual** series up to that point, never the model's own output,
  so this measures h-step accuracy repeatedly rather than error compounding
  over 60 steps. The same walk runs in the folds and on the test window, so
  validation and test measure the same quantity.
  **Per-family stride.** A full refit at every origin is not uniformly
  affordable: ARIMA/ETS refit in ~1s on a 1,200-row series, SARIMA in ~20s,
  and Prophet has no cheap state update at all. `ORIGIN_STRIDE` evaluates
  every 5th origin for SARIMA and Prophet, and the stride travels with the
  score. Measured end to end on 1,245 business-daily rows, test window 60:

  | h | model | origins | stride | points | MASE | cov95 | time |
  |---|---|---|---|---|---|---|---|
  | 1 | Seasonal Naive | 60 | 1 | 60 | 0.9019 | 0.967 | 0.0s |
  | 1 | ETS | 60 | 1 | 60 | 0.6683 | 0.950 | 31s |
  | 1 | ARIMA | 60 | 1 | 60 | 0.8877 | 0.933 | 70s |
  | 1 | SARIMA | 12 | 5 | 12 | 0.5198 | 1.000 | 230s |
  | 30 | ARIMA | 2 | 1 | 60 | 1.3784 | 0.983 | 2.3s |

  Coverage is a real proportion again (0.933-0.967 against a nominal 0.95)
  rather than the 0.0-or-1.0 it could only take on a one-row window.
  **The stride spends exactly what the floor protects**, and that is stated
  rather than hidden: SARIMA at h=1 scores 12 points, below the 60-point
  floor every other row clears, so its row carries a caveat naming the
  stride, the origin count, the points scored and the shortfall. A strided
  row is not comparable like-for-like with a full walk and the table says
  so.
  Two correctness details in the same change: a strided model's skill score
  is computed against the benchmark's error **on that model's own subset of
  origins** (`b_mean[pos]`), not the full window, or it would be comparing
  errors over two different sets of days; and `_record_fit` now reads the
  info of the last origin actually fitted, so degraded-fit labels survive
  the walk.

- **[2026-09-18 perf] The rolling walk was 3x slower than it needed to be,
  for three separate reasons.** Profiled per model over one fold (20
  origins, h=3, 1,185 train rows) rather than guessed at:

  | model | before | after |
  |---|---|---|
  | RandomForest | 101.3s | 7.6s |
  | XGBoost | 26.1s | 4.3s |
  | ETS | 12.0s | 4.7s |
  | ARIMA | 18.6s | 9.5s |
  | SARIMA | 32.6s | 31.7s |
  | **per fold** | **200.2s** | **69.5s** |
  | **whole run** | **16.7 min** | **5.8 min** |

  1. **Both tree models were single-threaded on a 4-core box.**
     `RandomForestRegressor` grows 200 independent trees and had no
     `n_jobs`; neither did `XGBRegressor`. One fit went 1.4s -> 0.40s.
     Invisible before the walk existed, dominant once every origin refits.
  2. **The prediction interval was recomputed at every origin.**
     `_oos_resid_std` runs a `TimeSeriesSplit` CV that refits the estimator
     three more times, and it ran 20 times per window -- 64% of
     RandomForest's runtime and 64% of XGBoost's. The residual spread is a
     property of the model and the window, not of each origin, so it is now
     measured at the first origin and the per-step half-width reused. The
     same fixed-model reasoning the walk already rests on.
  3. **The hardcoded stride table was wrong in both directions.** It
     over-strided Prophet, which turns out to cost 5.1s for all 20 origins
     here, and left RandomForest at full cost. Real cost depends on series
     length, feature count and machine -- none of which a table knows. The
     stride is now MEASURED: the first origin is fitted regardless, so
     timing it is free, and the projected total decides how many of the
     rest to run against `ORIGIN_TIME_BUDGET_S`.
     Prophet consequently gained evidence (4 -> 20 origins) while getting
     faster, and SARIMA settled back to the 4 origins its ~8s-per-fit
     earns.

  **`MIN_ORIGINS` had to be retuned by measurement too.** Set at 8 it
  capped SARIMA's stride at 2, leaving it on 10 origins at 80.5s -- SLOWER
  than the hardcoded table it replaced, and the fold total went UP to
  128s. At 4 it lands at 31.7s. The ordering is deliberate: the evidence
  floor outranks the time budget, so a very slow family overruns its budget
  rather than being scored on too few points, and its row carries a caveat
  naming the stride and the shortfall.

- **[2026-09-18 fix] Two defects in the striding itself, both found by
  running the real dataset rather than by reading the code.**
  1. **The stride was measured on the first origin, the one origin that is
     not representative.** It carries the one-off interval CV -- roughly
     four times the steady-state cost for a tree model -- so the projection
     ran ~4x high and strided models down to a fraction of the evidence
     they could afford. Measured on the second origin instead, which the
     walk wanted anyway:

     | model | before | after |
     |---|---|---|
     | XGBoost | every 3rd, 21 points | **every origin, 60 points** |
     | RandomForest | every 5th, 12 points | every 2nd, 33 points |
     | SARIMA | every 5th, 12 points | every 4th, 18 points |

     This changed the **ranking**, not just the precision: XGBoost went
     from 6th (MASE 0.8186) to 3rd (0.7042) purely by being scored on the
     evidence it had earned. RandomForest 1.1784 -> 1.0328. A stride chosen
     from a bad measurement is not a neutral speed knob -- it silently
     penalises whichever model the measurement misjudged.
  2. **"scored at every 2th origin".** `_ordinal` renders 1st/2nd/3rd and
     the 11th-13th exception.

- **[2026-09-18 fix] The stride floor guarded the wrong quantity.** It
  bounded ORIGINS, but each origin contributes `h` points, so the same
  floor of 4 origins meant 120 points at h=30 and **four** at h=1. A real
  run at h=1 reported
  `ARIMA · scored at every 13th origin (6 origins, 6 points)` -- six
  observations, ranked against models measured on sixty. Six numbers is not
  a weak measurement, it is noise.
  `MIN_POINTS_SCORED = 20` replaces `MIN_ORIGINS`, and `_measured_stride`
  takes `h` so it can convert. At eval_size 60: h=1 goes from 13 points (6
  on a slow model) to 21; h=3 and h=30 stay at 60. They were never affected
  -- each origin already carried enough points -- which is exactly why the
  flaw survived the h=3 run used to validate the walk and only surfaced at
  h=1.
  Where the floor leaves nothing to give (20 origins at h=1 is exactly 20
  points), an expensive model runs every origin and overruns its time
  budget rather than being scored on too little. That ordering is
  unchanged and deliberate.

- **[2026-09-18] `evaluation_mode`: "full" (the default) checks every day.**
  Striding is honest about what it costs -- the caveat names the shortfall
  -- but a row scored on 33 days is still being ranked against rows scored
  on 60, and that is an estimate rather than a comparison. "full" evaluates
  every origin, so every day in every fold and in the test window is
  checked and every model is scored on identical evidence. "budgeted" keeps
  the measured stride for when run time matters more than a settled
  ordering.
  Measured on the real 1,245-row series, one fold, h=3, 60-day window:

  | model | budgeted | full |
  |---|---|---|
  | ARIMA | 11 questions / 33 days / 10.1s | 20 / **60** / 19.6s |
  | XGBoost | 20 / 60 / 11.0s | 20 / 60 / 11.9s |
  | RandomForest | 11 / 33 / 16.3s | 20 / **60** / 26.6s |

  SARIMA is the dominant cost in "full": ~8s per fit x 20 origins x 5
  windows, so a whole run lands near 20 minutes against roughly 7 for
  "budgeted". Defaulted to "full" anyway -- the point of the evaluation
  floor was that a score computed on too little is a different quantity,
  and that argument does not stop applying at 33 days. The stride caveat
  simply never fires in this mode, because there is nothing to disclose.

- **[2026-09-18] MASE in this app is scaled against the benchmark: 1.00 IS
  the benchmark.** This is deliberately NOT Hyndman's MASE.
  Hyndman divides by the naive error measured on TRAIN, which makes the
  yardstick fixed and the metric comparable across runs -- a real virtue --
  but it puts the benchmark's own MASE at 1.0 only by coincidence. On the
  reference series it is **1.55**, because the evaluation window is ~1.5x
  choppier in absolute terms than the five-year average the denominator was
  built from: the price roughly tripled, so the same percentage swing is
  worth three times the pounds.
  That is correct and it read as a bug every single time it was seen,
  because "MASE 1.0 means as good as naive" is universally taught as a rule
  of thumb and is simply not an identity under that definition. Shipping a
  metric whose headline number needs a paragraph of defence every time is
  worse than shipping a slightly non-standard one that is self-evident.
  Both figures share the same denominator, so dividing one by the other
  cancels it and leaves `model_MAE / benchmark_MAE`. Measured:

  ```
  MODEL                 MASE   (raw)   SKILL   reading
  ARIMA                 0.28    0.41    0.90   beats it
  Linear/Ridge/Lasso    0.33    0.49    0.85   beats it
  Prophet               1.27    1.87   -1.03   LOSES to it
  Seasonal Naive        1.00    1.47    0.00   the benchmark
  ```

  Three things keep this honest:
  - **`raw_mase` rides along on every row**, carrying the standard
    train-referenced figure, and the table surfaces it as a tooltip. Anyone
    comparing against a MASE quoted elsewhere has the number.
  - **The gate still adjudicates on the raw values.** Dividing every row by
    the same positive constant leaves the ordering and the multiplicative
    promotion margin untouched, so no promotion decision changes -- the
    scaling is presentation, not policy.
  - **The fold drill-down is scaled against that fold's own benchmark**, so
    it matches the row it expands. A drill-down on a different scale from
    its own row would be worse than no drill-down.
  A two-column version (`MASE` + `vs BENCH`) was tried first and rejected:
  two MASE columns is more confusing than one, not less.

- **[2026-09-18 fix] The fit ignored the fold count and fold size the split
  screen showed.** `_series_fit_context` rebuilt the folds with
  `generate_rolling_folds(pre_test_dates, eval_size, gate_floor,
  max_folds=DEFAULT_N_FOLDS)` -- it took `eval_size` and `gate_floor` from
  the locked split but hardcoded the fold count, and passed the TEST width
  as the fold width. So:
  - setting "folds 1" on step 12 still ran four, and
  - a `fold_size` set apart from `test_size` was ignored outright.

  Both arguments now come from the split the user actually locked. Found
  while driving the UI in a browser: the split screen reported one fold and
  `GET /fit/status` came back `"fold 4/4 · SARIMA"`. Every value on the
  screen was right and every value in the engine was wrong, which is why
  no unit test caught it -- the two sides were never compared. The new
  tests build a session through the real endpoints and assert the fit
  context matches what the split endpoint returned.

- **[2026-09-18] Acting on an external review. Two of its findings were
  real; three were environmental or already wrong, and are recorded here so
  the same ground is not re-walked.**

  **Real — the per-series gate advertised a fallback that does not exist.**
  `split.py`'s docstring said a series below the gate is "flagged for
  rolling-origin CV on their own train data", and the screen said
  "N series fail the gate → rolling-origin CV on train". Neither is true:
  `generate_rolling_folds` requires `train_end_idx >= gate_floor`, so a
  below-gate series yields **zero** folds and `_series_fit_context` returns
  `Not enough history to build even one validation fold`. Verified on a
  two-series panel: the split reported `cv_fallback_count=1` for SHORT while
  the fit context for SHORT hard-stopped.
  Resolved toward the behaviour the code already has, which is also the one
  chosen for the dataset-wide floor: **below the gate is not modelled.**
  `cv_fallback_*` is renamed `below_gate_*` and both screens now say "not
  modelled". A promise in a docstring that the engine contradicts is worse
  than no docstring.

  **Real — `chronological_split`'s docstring still advertised three
  labels.** It returns `train | test`; the third label went when the split
  collapsed to two boundaries. Corrected, with the reason.

  **Half-real — the group-wise datetime fill.** The review called
  `apply_feature_imputer`'s bare `out[col].ffill()` under a strategy named
  `ffill_in_group` a live bug: SKU B inheriting SKU A's timestamp. It is
  **not live** -- every caller runs `_select_series` first, so the frame is
  always one series and there is no second group to leak across. But the
  name promises a groupby that was not there, which is exactly the gap that
  becomes a silent bug the first time someone calls it on a full panel. It
  now takes `group_keys` and really does group, and raises rather than
  silently doing the wrong thing when asked to group by columns the frame
  does not contain.

  **Not real — "143 passed, 5 failed".** The same four files pass 148/148
  here (143 + 5 = 148, so the same tests ran). Four of the five are the
  holiday-feature tests, and `features.py:162` returns an empty frame when
  the optional `holidays` package is absent -- an environment without it
  fails exactly those four. The fifth,
  `test_differencing_order_zero_for_stationary_series`, uses a fixed seed
  and passes here on statsmodels 0.15.0; a different statsmodels version
  will move the ADF p-value. Worth recording: `_differencing_order` returns
  d=1 for **3 of 60** white-noise series, which is the nominal 5%
  false-positive rate of an ADF test at alpha=0.05 -- statistically
  expected, not over-differencing.

- **[2026-09-18] The review's four remaining points, worked through. Two
  were already correct in the code; two were real and are now fixed.**

  **Already correct — the detrending space.** The review suspected trend
  STRENGTH was measured on the original-scale target while the trend LINE
  was fitted after the variance transform. It is not: `_fit_one_model`
  transforms first and hands the transformed series to
  `_fit_one_model_untransformed`, which is where `decompose_trend_seasonal`
  runs. Verified by instrumenting a real fit -- with a log transform active
  the fitter saw a series topping out at 7.04 against an original-scale max
  of 1141.27. A regression test now pins the ordering, because the code did
  not previously make it visible.

  **Already correct — the selection description.** `select_features` never
  claimed to be mutual information. But its *justification* had expired:
  both it and the README said the spec's options "need a fitted model this
  app doesn't build (no Phase G)". Phase G exists. The real reason the
  filter stayed is different and still valid -- selection runs BEFORE the
  fit inside every fold, so a model-based ranking needs its own nested fit
  per fold per candidate set. Rewritten to say that, and to say plainly
  that a |Pearson r| filter sees monotone linear association and misses
  everything else. A justification that has stopped being true is worse
  than none.

  **Fixed — an unknown target silently became a synthesised feature.**
  `y.shift(k)` propagates a NaN and `rolling(w)` needs w non-NaN values, so
  one unknown observation voids every window spanning it. `clean_features`
  then median-filled the result, handing the model a value indistinguishable
  from a measured one. The fill is unavoidable (estimators reject NaN); the
  indistinguishability was not. `clean_features` now emits
  `history_incomplete`, a 0/1 column marking rows whose history contained an
  unknown, so the model can learn "this row was reconstructed". Structural
  head rows are dropped as before and are not flagged -- they are NaN by
  construction, not because anything was unknown. Verified reaching the real
  feature matrix through pruning and selection on a series with a six-day
  outage.

  **Fixed — the engineered-feature transform was not actually frozen.**
  `clean_features` re-derived its medians on every call, including each
  recursive step, whose window has grown by one **predicted** row. So the
  transform was a moving target and the model's own output could feed back
  into the values it was next fed. `FoldTransformers` now carries
  `feature_medians`, fitted once and passed back in; `clean_features` takes
  a `medians` argument and, when given one, transforms only. A column that
  never needed filling at fit time but does later falls back to that
  window's train rows rather than inventing a zero, and says so in the meta.

  **Also added: `tests/test_leakage.py`, the review's suggestion A-F.**
  Every other test checks a function returns the right thing for its input.
  These check the harder property: corrupt the rows a stage must not see and
  assert its output is bit-for-bit identical. Future feature values cannot
  move the train imputation or the engineered medians; a changed validation
  target cannot move selection; changed test rows cannot move the scaler;
  fold 2's rows cannot move fold 1's parameters -- **with a mirror test
  asserting fold 2's own parameters DO move**, so the first cannot pass
  vacuously; one series never inherits another's forward-filled timestamp;
  and the origins tile the evaluation window exactly once at every horizon.

- **[2026-09-18] Step 12's controls: two-box horizon, detected `m`, and
  editable window sizes.**
  **The horizon is a count and a unit, with the resulting period count
  always on screen.** `1 month -> h = 22 periods (22 per month, measured
  from this file's timestamps)`. Hiding that number behind a unit label is
  what produced the original defect, so the explanation string travels with
  the value and both come from the same server call -- they cannot drift
  apart. The unit dropdown is filtered by detected cadence: monthly data is
  offered month/quarter/half-year/year and never day or hour, and an
  irregular cadence is offered no calendar unit at all, because "1 month"
  has no fixed number of rows behind it there.
  **`m` is presented as detected, not chosen.** `suggested_m_for(label)` is
  now the single place the cadence -> cycle-length mapping lives (hourly 24,
  daily 7, weekly 52, monthly 12, quarterly 4), and the field says so while
  remaining overridable for the cases detection cannot see.
  **Test size, fold size and fold count are editable, with the floor
  enforced on input.** Typing 10 is rejected with the reason rather than
  silently accepted or silently raised to 60, and a rejection keeps the
  last valid split on screen so the number can be corrected in place --
  `state.splitError` rather than `state.fatalError`, because a bad window
  size is correctable input, not a dead end. The POST validates before
  persisting, so a rejected configuration never becomes the stored one.
  **The data budget is one live sum**, since folds are not a single block:
  `test + n_folds x fold_size + first-fold train`. On 1,245 rows with the
  defaults that is `60 + 4x60 + 60 = 360`, leaving 885 spare; at 6 folds it
  is 480. An over-ambitious combination is visible as arithmetic on the
  screen where it is typed, not as a failure three screens later.
- **[2026-09-18] Calendar coverage, closing the diagnostic gap noted
  above.** `FrequencyResult` already carried `agreement`, `is_irregular`
  and `missing_periods` from step 8; they were simply never surfaced next
  to the split. `GET /split` now returns a `calendar_coverage` block.
  Measured on three shapes of the same 1,245-row series:

  | file | agreement | is_irregular |
  |---|---|---|
  | calendar daily | 1.000 | False |
  | business daily | 0.801 | True |
  | daily minus every Friday | 0.834 | True |

  Both of the shapes that `gap_pct` and `observed_frac` are blind to are
  caught here, and the note says the consequence out loud: when the gaps
  do not agree on one cadence, `m` may not describe a real cycle and every
  seasonal term downstream is fitting a pattern the calendar does not
  support.

- **[2026-09-17 fix] The rest of the NaN story: every fitter now survives a
  recording outage.** Running a series with a five-day gap end to end
  showed the remaining damage was worse than "silently wrong" — *every*
  model failed outright and vanished from the table via the caller's broad
  `except`:
  - **ETS/ARIMA/SARIMA raised `ValueError: No supported index is
    available`.** `dropna()` doesn't just delete the period, it leaves a
    non-contiguous index that statsmodels refuses to forecast from. Fixed
    by keeping a clean `0..n-1` index with the NaN intact
    (`_contiguous`). ARIMA/SARIMAX need nothing further — the Kalman
    filter treats NaN as a genuinely missing observation, which is
    strictly better than the gap being closed. `ExponentialSmoothing`
    can't take NaN at all (it returns a NaN forecast), so it gets
    `_fill_gaps_keeping_phase`: same phase one cycle back first, then
    interpolation. Imputation on the time axis, never deletion.
  - **All three ML models raised `Input y contains NaN`.**
    `clean_features` imputes the features but the target keeps its NaN,
    and sklearn/xgboost reject an unlabelled row. Rows with an unknown
    label are now dropped from the training matrix — which is not the
    same as dropping them from the series, since features were already
    built on the full positional array, so every other row's lags still
    reach back to the right periods.
  - **TSB read an unrecorded period as a non-occurrence.** It updates the
    occurrence probability *every* period, so a gap actively drove the
    probability down — treating "nobody wrote it down" as evidence that
    nothing happened. Unrecorded periods are now skipped entirely, and the
    seed uses observed periods only. Croston keeps NaN out of the
    demand-size pool while still letting the period advance the
    inter-demand clock, since time did pass. `_bootstrap_interval` needed
    the same guard — `NaN != 0` is True, so a gap would otherwise land in
    the resampling pool and turn every draw into NaN.

  Verified end to end on a 340-row daily series with a real five-day
  outage: **`fit failures: none`**, where previously ETS, ARIMA, SARIMA,
  Linear, RandomForest and XGBoost all failed.
- **[2026-09-17] The gate and selection tables show what each row actually
  fit.** Same fix as the step 30 table, for the same reason: a run came
  back with ARIMA and SARIMA identical across all eight metric columns and
  no way to tell whether that was a collapse or a coincidence. The label
  `_score_on_test` already returned is now rendered, so `ARIMA(2,1,2)`
  against `SARIMA(1,1,2)x(1,0,1,7)` is legible at a glance. It earned its
  place immediately — a Prophet row showed base and tuned both reading
  `Prophet(cps=0.05, additive)`, i.e. the search settled back on trial 0.
  The gate's wording was corrected to match: two identical rows now read
  "identical to base — the search found nothing better" rather than the
  plainly false "better on validation, worse on test".
- **[2026-09-17] The test window reports the full metric set, but the gate
  still decides on MASE alone.** `_score_on_test` originally returned only
  MASE/MAE/RMSE, which made a promotion impossible to sanity-check — a
  3% MASE gain tells you nothing about whether the winner also drifted in
  bias or lost interval coverage. It now also computes MAPE (suppressed
  on intermittent/lumpy series, same rule as step 30), sMAPE, skill
  against the benchmark's test MSE, bias% and coverage, all shown on the
  step 32 and 33 tables. This deliberately does **not** change what
  anything ranks on: step 31 still scores trials by MASE and the gate
  still compares MASE, per the spec's "MAPE/R² report, don't rank" split.
  The benchmark's own skill is pinned to 0.0 since skill is measured
  against it.
- **[2026-09-17 fix] Switching series on the tuning/gate/selection screens
  discards the run.** `changeDeSeries` handled screens 13, 15 and 16 but
  not 17-19, which all render a series picker — so switching series there
  left the previous series' tuning results, gate verdicts and download
  ticks on screen under the new series' name. It now clears the whole
  Phase G state and restarts from the base validation on screen 16, which
  is the only honest destination: the new series has no tuned result yet.
- **[step 32] The hard floor compares to the benchmark's own test MASE,
  not to a literal 1.0** — a deliberate deviation from the spec's wording.
  The spec says "MASE >= 1.0 on test", which assumes the benchmark's own
  MASE sits at 1.0. It does not: MASE's denominator is the in-sample
  one-step naive error while the benchmark row's score is its
  out-of-sample multi-step error, so on a series seasonal naive forecasts
  badly its own MASE lands well above 1. Reading 1.0 literally would
  disqualify models that beat the benchmark outright — the same mistake
  this project already made once in the step 30 caveat. `loses_to_benchmark`
  therefore compares against the real benchmark score and falls back to
  1.0 only when there isn't one.
- **[step 32] The test window is exactly `h` periods, and the screen says
  so.** Step 12 sizes it as `unique_periods[-h:]`, so the promotion verdict
  rests on `h` observations while the VAL column averages several folds.
  The two columns can therefore differ by more than model quality alone.
  That thinness is inherent to never touching the window until now, so it's
  stated on the screen rather than smoothed over — a reader comparing a
  VAL of 0.29 against a TEST of 1.49 needs to know the second is three
  points.
- **[step 32] The hard floor outranks a promotion.** Observed on a real
  run: tuning improved XGBoost by 34% on the test window and the gate
  would have promoted it, but both base and tuned still lost to seasonal
  naive, so both are refused. "Tuned beat base" and "either is worth
  shipping" are separate questions and the second one wins.
- **[step 33] Rejected configurations are disabled, not absent.** A user
  who sees *why* only the base model is offered trusts the pipeline more
  than one who finds a model silently missing — so the rejected row stays
  on screen with its reason, and an expert can force-enable it behind an
  explicit confirmation. The override is recorded and shown as a banner
  rather than quietly honoured.
- **SARIMA's "residual refinement" tuning is not implemented.** The
  wireframe lists SARIMA with "already order-searched at step 29 —
  residual refinement only, few trials". Its order search already happens
  at step 29, what remains is genuinely marginal, and there's no honest
  small implementation of "residual refinement" that isn't just a second
  order search. It's listed in the step 31 reference table with that
  reason visible, alongside ETS/ARIMA/Seasonal Naive, rather than offered
  as a control that does nothing.
- **Real libraries replace this project's "everything from scratch"
  convention here, deliberately.** Every earlier phase (steps 1-27)
  implemented its statistics from scratch specifically because a
  defensible from-scratch substitute existed (OLS, a KDE, a t-distribution
  p-value). There is no honest substitute for ARIMA's Kalman filter, ETS's
  AICc model search, or Prophet's changepoint model — attempting one would
  produce something that *looks* like real fitting while being
  numerically wrong, which is worse than a heavier dependency list. So
  Phase G uses `statsmodels` (ETS, ARIMA/SARIMA, ADF/KPSS, Ljung-Box),
  `prophet`, and `scikit-learn`/`xgboost` for the ML family. Croston/SBA/TSB
  stay hand-written, per the spec's own instruction that they're "just
  parameter sets" with a ten-line forecast — no library needed or used.
- **Long-running fits run as a background job the frontend polls**
  (`jobs.py`: a plain `threading.Thread` + an in-process job registry,
  matching the rest of this app's prototype-grade in-memory session
  storage). Fitting a handful of selected models plus the benchmark
  across 5 rolling-origin folds takes real seconds on a small monthly
  series in practice (observed: ~12s for 3 selected models, ~47s for 7)
  and scales with however many models the user checks — a synchronous
  request would either time out or block the whole (single-threaded dev)
  server for other users.
- **Step 28 fits exactly the models the user checked on the eligibility
  screen — it does not re-rank and cap at an automatic top-2/3.** An
  earlier version of this endpoint recomputed eligibility and called a
  `build_shortlist(rows, size=3)` helper that silently discarded whatever
  the user had selected in favour of its own top-3-by-rank pick — checking
  "all eligible" upstream had no effect on what actually got fit. Fixed by
  reading the same `eligibility_selection` the Phase E2 screen already
  records and fitting precisely that set (`select_shortlist`, in
  `modeling.py`), defaulting to every eligible/degraded row only when
  nothing was ever explicitly recorded. `build_shortlist` (the old
  top-N ranker) is kept as a separate, tested function for anyone who
  wants the spec's literal automatic-shortlist behavior, but the app
  itself no longer calls it.
- **Rolling-origin folds are carved entirely within the train +
  validation region step 12 already produced** (`folds.py`), stepping the
  origin back by one horizon at a time, gated by the same `n >= max(5h,
  3m, 30)` floor step 12 itself uses. The true test window is never
  touched by step 30 — it stays untouched for a future step 32's
  adjudication. A series with too little history simply gets fewer folds
  (down to zero, at which point the series is reported as
  under-validated) rather than a fabricated one.
- **ETS's "AutoETS" is a small bounded AICc grid search over
  trend×damped×seasonal combinations** via `statsmodels`'
  `ExponentialSmoothing`, not a literal port of a dedicated AutoETS
  implementation (`statsmodels` doesn't ship one). The seasonal
  candidates are only offered when there's enough history (`n >= 2m`,
  matching step 20B's own ETS-seasonal gate) — this is genuinely what
  makes it "collapse to SES or damped Holt on short series," not a
  separate special case.
- **ARIMA/SARIMA's differencing order comes from real ADF+KPSS agreement**
  (`_differencing_order`): `d=0` only when ADF rejects a unit root *and*
  KPSS fails to reject stationarity; anything else differences once.
  Bounded at `d<=1` — chasing `d=2` on a short series overfits the
  differencing choice itself, which is a documented simplification, not
  the spec's unbounded ADF/KPSS procedure. The `(p,q)`/`(P,Q)` search is
  similarly bounded (`p,q ∈ {0,1,2}`, `P,Q ∈ {0,1}`) to keep a single
  fold's fit within a few seconds; seasonal differencing `D` is set from
  step 18's own `assess_seasonality` strength label (`"strong"` → `D=1`)
  rather than a separate seasonal unit-root test, reusing an existing
  diagnostic instead of adding a new one.
- **The ML family's per-fold features reuse Phase F's real functions
  directly** (`generate_calendar_features`, `generate_holiday_features`,
  target-lag/rolling/exogenous generation, cleaning, pairwise-correlation
  + VIF pruning, selection) — steps 28-30 do not reimplement feature
  engineering, they call the exact same fold-scoped, train-only pipeline
  Phase F's own screen shows the user.
- **Direct-strategy ML fitting trains one model per horizon step, and
  each step predicts its own row** — `y_lag_i` features trained with
  `shift(i)` must be evaluated at the row `i` steps past the forecast
  origin, not always the row immediately after train. An earlier version
  of this code got this wrong (every step predicted the same first-
  validation row using different lag depths); the regression is now
  covered structurally by construction (`predict_step` is a parameter
  independent of the lag `shift_amount`, not conflated with it) and
  caught the bug during development, not after.
- **Recursive-strategy ML fitting fits one model once, then feeds its own
  predictions back in as if they were observed** — each step's lag/
  rolling features are regenerated against a working series that grows
  by one (predicted) point per step. The calendar/holiday timeline for
  the next step is genuinely known ahead and is appended for feature-
  building purposes; the target value at that same row is deliberately
  left `NaN` (never read, since the model's own lag floor is 1 and can
  only reach back to the row before it) rather than peeked at. Prediction
  interval width grows with `sqrt(step)` as a documented, simple
  approximation of the real compounding-error effect the spec describes
  — not a rigorously derived recursive-forecast interval.
- **Prediction intervals are approximate almost everywhere except
  Prophet and ARIMA/SARIMA/ETS**, which get real intervals from their own
  libraries. ML models (Linear/RF/XGBoost) get a `mean ± 1.96 ×
  out-of-fold-residual-std` normal approximation — a real, computed number,
  but not conformal prediction. Croston/SBA/TSB get a genuine bootstrap
  over the demand-size and inter-demand-interval distributions (200
  resamples), matching the spec's explicit instruction that these
  families have no analytical likelihood to draw an interval from.
- **[2026-09-16 fix] Two real bugs, caught by the user reading a live
  results table, not guessed:**
  (1) `_fit_one_model` called `fit_forecast_ets(train, m, h)` without the
  row's `variant`, so both ETS eligibility rows ("nonseasonal, damped" and
  "seasonal") ran the identical unconstrained AICc grid search and
  returned byte-identical metrics every fold. `fit_forecast_ets` now takes
  `variant` and constrains the seasonal-component search accordingly —
  `"seasonal"` must include one, anything else must not.
  (2) ML interval width was built from **in-sample training residuals**
  (`y_train - model.predict(X_train)`), and RandomForest/XGBoost can
  nearly memorize a small training fold — measured on one real fold, an
  XGBoost in-sample residual std of 0.002 vs. an out-of-fold std of 2.53,
  over 1000x apart — which is what produced 95%-nominal intervals with
  ~5-20% actual coverage. This is exactly what the module's own docstring
  said it would use (`scikit-learn ... TimeSeriesSplit`) but never
  actually called. Fixed with `_oos_resid_std`: a real `TimeSeriesSplit`
  cross-validation loop that fits on each split's training rows and pools
  residuals from the held-out rows, falling back to the in-sample
  estimate only when a fold has too little data for even one split.
  Prophet had a smaller version of the same problem — it never set
  `interval_width`, so it defaulted to an 80% interval while being graded
  against a 95% coverage target regardless of fit quality; now pinned to
  `interval_width=0.95`. Separately checked and *not* a bug: the
  benchmark's own aggregate MASE landing well above 1.0 on a real series.
  Reproduced the same fold/MASE code on a synthetic trend+seasonal+noise
  series and it correctly self-normalized to ~1.05 — the formula is
  sound; a real series printing far from 1.0 is a legitimate signal about
  that series (a level shift or trend break between training history and
  a validation fold), not proof of a scale bug.
- **[2026-09-17 follow-up fix] The ETS variant fix above wasn't the whole
  story.** After deploying it, the two ETS rows still came back
  byte-identical on a real series. Cause: `can_seasonal` also required
  `(y > 0).all()` — a positivity guard that only matters for
  *multiplicative* seasonal/trend, and this search never offers
  multiplicative (the loop only ever tries `seasonal in (None, "add")`).
  Any fold whose training window touched a single zero or negative
  target value (common on demand/count series) silently forced
  `seasonal_options = [None]` regardless of which variant was requested,
  so "seasonal" quietly collapsed back to nonseasonal every time. Verified
  with `statsmodels` directly that `ExponentialSmoothing(..., seasonal="add")`
  fits fine on data containing zeros and negatives — the guard was
  guarding against a mode this code doesn't use. Removed; kept the real
  `n >= 2m` seasonal-history requirement, which is the same gate step
  20B's own eligibility screen already uses.
- **[2026-09-17] A RESULT column opens each row's per-fold breakdown.**
  The summary row is a mean across folds, which hides the thing that
  usually matters — whether a model is *consistently* decent or swings
  wildly and gets rescued by averaging. Every fold's full metric set was
  already computed and then discarded at aggregation; it's now returned
  per row (`_fold_metrics_json`) and rendered as an inline expandable
  panel, joined to the fold windows already in the payload so each row
  names the dates it was scored on. Two of these numbers exist *only*
  here — `r2_oos` and `beats_benchmark` have no aggregate equivalent —
  along with the MASE-by-horizon breakdown and the row's own caveat text
  (the banner above lists caveats only for flagged rows). Multiple rows
  can be open at once. This screen also gets a wider layout
  (`.wizard.wide`, 1180px) applied only while the results table is shown:
  13 columns don't fit the wizard's usual 560px column, and before this
  the last columns — including the new control — were scrolled off the
  right edge entirely.
- **[2026-09-17 fix] ETS prediction intervals now widen with the horizon.**
  They were `mean ± 1.96 × std(fit.resid)` — a flat band, identical width
  at step 1 and step 200, while ARIMA/SARIMA get properly widening
  intervals from statsmodels' `conf_int`. On a real run that showed up as
  ETS covering 0.85-0.86 on early folds against ARIMA/SARIMA's 0.97.
  `_ets_interval` now bootstraps whole forecast paths with `simulate()`
  and takes the 2.5/97.5 percentiles, so the spread grows the way the
  fitted model actually implies, falling back to the flat band only if
  simulation is unavailable. Measured on held-out data across 15 runs:
  for a level-only (SES) fit — which is what the real series selected —
  empirical 95% coverage went from **0.74 to 0.95**; for a damped trend,
  0.87 → 0.91; for an additive trend, unchanged at 0.91. Worth noting the
  band legitimately stays near-flat for a small-alpha SES, whose forecast
  variance `σ²[1+(h−1)α²]` genuinely barely grows — "flat" is only wrong
  when the model implies otherwise.
- **[2026-09-17 fix] Every row now reports what it *actually* fit, and a
  variant that silently degraded says so.** Two ETS rows kept coming back
  byte-identical on a real series even after both earlier ETS fixes, and
  there was no way to tell why, because `fit_forecast_ets` recorded the
  winning configuration in `info["config"]` and nothing ever surfaced it.
  There are two paths where a `variant="seasonal"` call legitimately
  returns a model with no seasonal term — the `can_seasonal` guard (a
  fold's window is shorter than `2m`, which the *eligibility* screen can't
  catch because it checks the full train series, not each rolling fold's
  shorter prefix) and the `best is None` fallback (no seasonal fit
  converged, so it drops to a bare SES). Since the nonseasonal variant's
  own search frequently settles on that same bare SES, the two rows come
  out identical with nothing explaining it. Both paths now set
  `info["degraded"]` with a specific reason, `_run_base_validation`
  collects per-fold fit labels (`_summarise_fit_labels`, reporting the
  distinct set with counts — folds routinely land on different orders, so
  a single label would be a lie), and the row carries a `fit_label`
  rendered under the variant name. A degraded seasonal fit also raises a
  caveat naming how many folds it affected. ARIMA/SARIMA got the same
  self-describing label, which makes "is SARIMA actually fitting a
  seasonal term here?" answerable by reading the table instead of by
  adding print statements.
- **[2026-09-17 fix] The "underperforms Seasonal Naive" caveat compares
  against the benchmark's own MASE, not against 1.0.** The first cut of
  this caveat tested `mase >= 1.0` literally, which is wrong: MASE's
  denominator is the *in-sample one-step naive* error, not the
  benchmark's out-of-sample score. The two only coincide when seasonal
  naive forecasts about as well out-of-sample as its own in-sample
  differences. On a daily series with no real weekly seasonality it
  forecasts far worse than that — observed on a real run, the benchmark's
  own aggregate MASE was 2.95 — so every model sat above 1.0 while
  beating the benchmark on all four folds with positive skill (ETS 1.76
  at skill +0.41, XGBoost 1.82 at skill +0.74). The flat test flagged all
  of them as underperforming, which was a false claim on every row of the
  table. Now `underperforms_benchmark()` compares to `bench_agg.mase`
  (which was already computed and, until this fix, entirely unused),
  keeping the independent `skill < 0` test as a second trigger since MASE
  and skill disagreeing is itself worth surfacing. This is also the
  clearest worked example of why the benchmark's own MASE is not
  pinned to 1.0 — see the note above.
- **[2026-09-17 fix] A model that loses outright to the benchmark gets its
  own caveat, not just a low rank.** The gate is intentionally permissive
  (Phase E2's own principle: "the gate decides what's allowed to compete,
  not who wins") — that means the results table will regularly contain
  models that never had a real chance (observed on a real run: Prophet at
  skill -19.6, Linear at -1.06, both having passed the gate cleanly on
  row count and feature ratio alone). Rather than tighten the gate, any
  non-benchmark row with `MASE >= 1.0` or negative skill now gets an
  explicit `"underperforms Seasonal Naive"` caveat — which also puts it
  in the same muted `elig-degraded` row styling as any other caveat, so
  it doesn't sit visually level with a row that actually beat the
  benchmark.
- **MAPE is suppressed (not computed) for the whole series when step 14
  labeled it Intermittent or Lumpy**, per the spec's explicit rule to
  drop it entirely on sparse series rather than report a technically-
  defined but meaningless number. The underlying `mape()` function still
  guards `y=0` and reports the excluded-point count for every other
  series, so "MAPE on 60% of the window" is never silently presented as
  a full-window MAPE.
- **Croston/SBA is always fit as SBA specifically**, never plain Croston.
  Phase E2's eligibility rows only ever produce one `"Croston/SBA"` row
  with variant `"standard"` (the two aren't distinguished upstream), and
  SBA's bias-correction factor makes it a strict improvement over plain
  Croston for the same alpha — a reasonable default given the two share
  one shortlist slot, not a claim that Croston itself was evaluated and
  lost.
- **The "N of M tunable models selected" checkbox UI is a real, working
  selection control with nothing behind it yet** — since step 31 isn't
  built, checking a box records a client-side selection (filtered to
  only the rows the spec itself calls tunable: not the benchmark, and
  not ETS/ARIMA/SARIMA, whose order/variant search already happened at
  step 29) and nothing more. The screen says this explicitly rather than
  implying tuning will run.
- **[2026-09-20] The step 17 variance plot was six bare dots; it is now a
  scatter with axes and the fitted line.** The old `renderBlockVarianceChart`
  drew a `<polyline>` through the blocks *in chronological order* on a
  60px-tall box with no ticks, no labels and no fit — which is actively
  misleading, because the whole point of the test is the relationship
  between two quantities, not the path between consecutive blocks. It is
  now a `scatterChart` (new, alongside `lineChart` in the chart kit) with
  numeric ticks on both axes and the OLS line the slope actually refers
  to, recomputed in the browser from the same `block_means`/`block_stds`
  the backend regressed. When a transform is accepted the "after" test is
  plotted the same way underneath, so the flattening is visible rather
  than asserted in a one-line note. `renderSeasonalityChart` got the same
  treatment, and the histogram/boxplot's hardcoded `#1a1a1a`/`#fff`/
  `#e2e0dc` were swapped for tokens — they were invisible in dark mode.
- **[2026-09-20] A trained model can be saved under a name, and Predict
  runs it on a new file.** Two decisions worth recording:
  1. *A saved model is the step 35 bundle itself*, written to disk under
     the chosen name, not a re-derived artifact. `test_registry.py` pins
     that the zip served from `/api/models/<id>/bundle` has the same
     contents as the one served from `/api/files/<id>/bundle`. Anything
     else means the thing the user downloads and the thing the app runs
     are two products pretending to be one.
  2. *Predicting shells out.* `registry.run_prediction` unpacks the
     bundle into a temp directory and runs its own `inference.py` in a
     subprocess. Importing the estimator in-process would be faster and
     would leave the bundle's code path exercised only by the test suite.
     This way a bundle that does not work fails in front of the person
     who made it.
- **[2026-09-20 fix, found in the browser] A presentation attribute loses
  to any CSS rule, so the forecast's 95% band was invisible.** The chart
  kit sets `[data-chart] polyline, [data-chart] polygon { fill: none }`
  to stop a stray polyline being filled. The interval band is the one
  polygon that *is* a fill, and it set its colour with an inline `fill=`
  attribute — which that rule beats. The legend advertised a band that
  was not drawn. The catch-all now reads `polygon:not(.series-band)`. In
  the same pass: a three-day forecast rendered its x axis as "Feb 23"
  three times, because `shortDate` is month+year; the forecast chart now
  uses day+month unless the range spans more than four months.
- **[2026-09-20] The column gate has three outcomes, not two.** The spec
  for this was "check the uploaded file has the same raw columns as the
  training file". Taken literally that refuses a file which merely grew a
  column, which is the common and legitimate case. So: *identical header*
  passes as an exact match; *every column the model reads is present, but
  the header differs* passes with the differences named; *a column the
  model reads is absent* is refused. Only the third blocks, and it blocks
  in `POST /api/models/<id>/predict` as well as in the browser — a check
  only the frontend runs is not a check (`test_the_gate_is_enforced_on_the
  _server_not_only_in_the_browser`). Note the gate is about columns and
  nothing else: a file with the right header on the wrong cadence passes
  it and is then refused by the bundle, which is the layer that knows.
- **[2026-09-20 fix] `format="mixed"` silently read one date column in two
  different orders, and the dd/mm-vs-mm/dd disambiguation was gated on a
  signal that could never fire.** Reported against a clean 600-row daily
  file in `dd-mm-yyyy`. What the user saw: 708 periods, 108 invented
  gaps, twelve "recording outages", a level shift at ~2024-12-24, 15.3%
  missing, an Intermittent/Lumpy diagnosis at ADI 36.5, and a column
  literally named `date` offered with the role **Ignore**. Every one of
  those was correct arithmetic on wrong dates.

  Two independent faults, both from the same root:

  1. *Phase A (roles).* `_date_parse_rate` called `pd.to_datetime` with no
     `dayfirst`. pandas infers `%m-%d-%Y` from the first value
     (`01-01-2024` being ambiguous) and returns NaT for every row whose
     day exceeds 12 — 360 of 600 rows, a 0.40 parse rate, under the 0.95
     threshold, so no date column was suggested.
  2. *Phase B (coercion).* `_resolve_date_column` did try both orders, but
     only when the first attempt *failed* on more than 2% of rows. The
     first attempt falls back to `format="mixed"`, which parses each row
     independently: `13-01-2024` became 13 January (month 13 being
     impossible) while `12-08-2025` became 8 December. Two orders in one
     column, **zero parse failures**, so the disambiguation never ran in
     the one case it exists for — and a parse that cannot fail always won.

  The order is now read off the digits (`_field_order_hint`): a field
  above 12 can only be a day, and that pins the order before any parsing
  is scored. Only when no row breaks the tie does the old
  monotonicity/spacing score decide. Every caller that reads dates off a
  raw upload goes through `parse_date_series`, so Phase A's suggestion,
  the frequency probe and Phase B's coercion cannot disagree.

  The exported bundle now records `schema.date_field_order`, and
  `inference.py` parses with it rather than re-guessing from whatever the
  *new* file's first row happens to be — otherwise a model trained on
  August scores a file it reads as December.

  The seasonal-period default was collateral: `m=12` is the fallback used
  when no cadence is known, and on daily data 12 means twelve days, which
  means nothing. With the dates read correctly the cadence is daily and
  the default is 7. The gate screen's hint now says "observations per
  cycle, not months" out loud, since `12 = monthly` read as "12 months".
- **[2026-09-20] Step 30 has two checkbox columns, TUNE and SELECT.**
  Reported: ticking one model for tuning and pressing next still fitted
  and scored *every* shortlisted model on the validation folds and the
  test window. `_run_tuning_and_gate` filtered `to_tune` by the ticked
  keys but then looped `for row in shortlist`, so the tick only ever
  controlled the hyperparameter search, never the scoring.

  They are two separate costs and two separate questions — a tuning
  trial is a whole rolling walk, while carrying a model to the test
  window is one fit — so they are now two controls. The coupling is
  one-way: **tuning a model carries it** (a tuned configuration with no
  test score can never be promoted, so the request would be
  meaningless), while selecting a model says nothing about spending a
  search on it. Ticking TUNE ticks SELECT; unticking SELECT unticks
  TUNE; the other two transitions leave the partner alone. The
  implication is applied on the server (`carry_set |= tune_set`), not
  trusted to the browser. SELECT defaults to every scorable row, which
  is exactly what this did before the split — narrowing the default
  would have silently dropped rows nobody asked to lose. The benchmark
  has no SELECT box: it is the denominator every other row is reported
  against, so it is not the user's to drop. A request with no `carry`
  field at all still scores everything, so an older client keeps its
  behaviour.
- **[2026-09-20 fix] Step 33 said "1 checked" with no box ticked, and the
  row it had ticked was one the promotion gate rejected.**
  `_default_download_pick` ranked by test MASE among rows that were not
  `NOT_ELIGIBLE` — which includes `REJECTED`. A tuned configuration is
  usually rejected for missing the promotion *margin* while still
  holding the best raw test MASE, so the gate's own reject routinely won
  the default. The screen renders a rejected row as an "⊘ enable" pill
  rather than a checkbox, so the tick had nowhere to show: the footer
  counted it, nothing appeared ticked, and pressing "Refit on full
  history" would have deployed a configuration the gate turned down,
  with no override recorded against the run. "Selectable" now means
  exactly what the screen renders as tickable, so `REJECTED` is skipped
  alongside `NOT_ELIGIBLE`.
- **[2026-09-20] The VAL column says which folds it covers, and FOLDS is
  now FOLD WINS.** Two labelling defects, both of which sent a reader to
  the wrong conclusion.

  A user compared step 30 and step 32 and found ARIMA at MASE 1.78 on one
  screen and VAL MASE 0.65 on the other. Neither number was wrong: step
  30 averages **all** folds while `_score_on_folds` — the tuner's
  objective, reused to fill the VAL column — averages only the most
  recent `TUNING_INNER_FOLDS`. On that file ARIMA scored 5.29 / 0.73 /
  0.68 / 0.63 across four folds and SARIMA 33.97 / 0.68 / 0.71 / 0.58:
  excellent in three folds, catastrophic in the first, which is the one
  the VAL column drops. The screens disagreed because they measure
  different fold sets, under headings that read as one metric.

  The table now carries `val_folds` and `total_folds`, and both screens
  print "last 3 of 4 folds" under the heading, with the step 32 prose
  naming the consequence out loud: *a model that fails only in an early
  fold reads better here than it did there.* The 3-fold objective itself
  is unchanged — base and tuned configurations must be scored on
  identical folds for the promotion comparison to mean anything, and
  widening it would multiply the tuning cost.

  `FOLDS` was `agg.fold_wins`/`agg.fold_total` — how many folds a model
  **beat the benchmark in**, not how many it was scored on. "ETS
  nonseasonal 0/4" reads as "failed to score anywhere" and means "never
  won". Renamed to FOLD WINS.
- **[2026-09-22 fix] A file too short for the default split gave a dead
  end: no controls, no reason, and a spinner that never resolved.**
  `windowSizeControls(r)` returned `""` when there was no split result,
  and the rejection banner was nested *inside* it. That is fine when a
  user tweaks a window size after a good split — the banner says "the
  split below is still the last valid one" and the boxes are there to
  correct. But on a FIRST load there is no previous result, so the one
  case where the boxes matter most rendered nothing at all, the reason
  was swallowed, and `renderScreen10` fell through to
  "computing the split…" forever. Reported against a 400 on
  `GET /split?horizon_count=7&seasonal_period=1`.

  Fixing it needed a path for the numbers, because there was none: a
  refusal was a bare string. `SplitTooSmall` now carries the arithmetic
  as `detail`, `error()` emits it, `api()` attaches it to the thrown
  Error, and `doSplit` stores it in `splitErrorDetail` — which had been
  declared in state, with a comment describing this exact use, and never
  assigned.

  The boxes are now drawn from the good result when there is one and
  from the refusal when there is not, the banner renders independently
  of them (with wording that does not promise a "last valid" split that
  does not exist), the spinner is suppressed once a refusal is known,
  and the screen solves for the largest fold count that *would* fit —
  "Reduce the fold count" is not much help without the number.
- **[2026-09-24 fix] A yearly file failed cleaning: "Invalid frequency:
  AS. Did you mean YS?"** pandas 2.2 renamed the yearly aliases and 3.0
  removed the old spellings, so `AS` (offset) and `A` (period) went from
  a deprecation warning to a hard raise. Five sites carried them:
  `freq.py`'s `CADENCE_BUCKETS` and `OFFSET_TO_PERIOD_ALIAS`,
  `clean.py`'s `_ALIAS_APPROX_SECONDS` and its period-label formatter,
  `intermittency.py`'s resample map and `modeling.py`'s
  `FREQUENCY_TO_PANDAS_ALIAS`. Yearly was the only cadence affected, and
  it was the one cadence no test exercised.

  The fix is `AS`→`YS` and `A`→`Y`, but the useful part is the tripwire:
  `test_every_alias_in_the_tables_is_one_this_pandas_accepts` validates
  every alias in every table against pandas itself, so the next rename
  fails the suite instead of a user's upload. It checks the two
  vocabularies separately and deliberately — pandas accepts `MS` as an
  offset and rejects it as a period alias, and the reverse for `M`, so
  validating either table with the wrong call would pass while the
  product stayed broken. Keeping offsets and period aliases in one
  explicit mapping is what made this a five-line fix rather than a hunt.
- **[2026-09-24] The evaluation floor no longer demands 8 seasonal cycles
  of the test window.** `min_eval_points` was `max(60, 8m)`, which
  applied "see 8 seasonal cycles" to the *evaluation* window. Cycles are
  what a model needs to LEARN seasonality, and that requirement already
  lives on the training side as the `3m` term in `gate_floor`. Demanding
  them of the test window priced out every cadence coarser than daily:
  weekly (m=52) needed 416 points of test window alone — 24 years of
  history to run at all, 48 at the default fold count — and monthly 24
  years. Only hourly and daily were reachable.

  It is now a flat 60-point floor, which is what the reasoning actually
  rests on: coverage on a handful of points can only take a few discrete
  values and R² against their mean is unbounded noise, none of which
  depends on how far apart the points are. Measured effect at one fold:
  weekly 24 years → 5.3, monthly 24 → 15, hourly 24 days → 8. Quarterly
  and yearly are unchanged and still unreachable (180 quarters, 180
  years), because the flat 60 now binds — a deliberate stopping point,
  not an oversight. `test_the_seasonal_requirement_still_governs_the
  _training_side` pins that `3m` survives on `gate_floor`, since dropping
  it there too would let a model be fitted on under three cycles with no
  failing split to show for it.
- **[2026-09-24 fix] Holiday features could not be turned off.** The
  generator has always skipped on a falsy country, but the config
  endpoint read `(body["country"] or "US").upper()` — so an empty country
  was coerced straight back to US, and the picker offered no "(none)"
  option to send one anyway. Every dataset got US holidays: `is_holiday`,
  `days_to_next_holiday`, `is_thanksgiving` and the rest, whether or not
  the series had anything to do with them. A calendar from the wrong
  country is not a weak feature, it is a wrong one, and the selection
  filter can still rank it in on a spurious correlation.

  The picker now leads with "(none) — no holiday features", an empty
  country stores as `None`, and the panel says which features the current
  choice is generating. The default stays US, as asked. Measured on a
  600-row daily file: 50 features with US, 39 with none, 45 with IN —
  a different country really is a different calendar.

  Worth recording how this was missed: a unit test of
  `generate_holiday_features` passed the whole time, because it called
  the generator directly and never crossed the one line that made the
  switch unreachable. The test that catches it goes through the endpoint.
- **[2026-09-24] The evaluation floor scales with the cadence, and the
  default fold count fits itself to the file.** The flat 60-point floor
  left quarterly and yearly unreachable and monthly needing 15 years.
  Sixty points is sixty points to a metric, but not to a file: sixty
  daily rows is two months and every file has them, sixty monthly rows is
  five years of test window alone. A floor no monthly series can clear
  does not buy a better measurement — it refuses to measure, and what the
  user reaches for instead has no validation at all.

  `CADENCE_EVAL_FLOOR` is hourly/daily 60, weekly 26, monthly 12,
  quarterly 8, yearly 6; an unrecognised cadence keeps the strict 60.
  Separately, `n_folds=None` now means "as many as this file affords, up
  to four" — four folds on monthly data is four extra years of history,
  and a coarse file was failing on first load for a fold count nobody
  chose. A number the user types is still honoured exactly, and still
  refused if it does not fit. Measured: monthly 180 rows splits at 4
  folds, monthly 60 (5 years) at 1, yearly 20 at 1, quarterly 40 at 2.
  Monthly 3 years still cannot split, and that one is real — `gate_floor`
  is `max(5h, 3m, floor)`, so three seasonal cycles of training is 36
  months, which is the whole file.

  What pays for the lower floor is `LOW_EVIDENCE_POINTS = 30`: below it
  `coverage_95`, `r2_oos` and `skill` are suppressed rather than printed,
  the same way MAPE is suppressed on an intermittent series. Coverage is
  a proportion — on 8 points it can only land on nine values, so "0.875"
  is one observation either way and not a calibration — and R²/skill
  divide by the spread of a handful of numbers. MASE/MAE/RMSE stay:
  noisy at small n but well defined, and the ranking reads them.
- **[2026-09-24] Named holiday flags stop at the cadence that makes them
  duplicates.** At monthly and coarser a fixed-date holiday falls in the
  same period every year, so the flag restates a calendar feature.
  Measured on a 180-row monthly file: `is_christmas_month` was
  bit-for-bit `month == 12`, and `is_thanksgiving_month`,
  `is_black_friday_month` and `is_singles_day_month` were three copies of
  `month == 11` — five of the eight identical to a month test, the rest
  near-duplicates. Not merely useless: selection ranks on |r| with the
  target, so duplicates crowd real candidates out of the feature budget,
  and VIF pruning then cleans up collinearity that never needed creating.
  Monthly and coarser now generate `n_holidays_in_period` only (the count
  does move with the moveable feasts) and record the rest as skipped with
  the reason. Weekly keeps them — Dec 25 lands in a different ISO week
  each year. Daily and hourly are unchanged.
- **[2026-09-24] The holiday control moved from the bottom config panel to
  the row under STRATEGY**, with the subdivision picker following the
  country it qualifies, and a line saying what the current choice is
  actually generating — which differs by cadence, so a control that does
  not say so reads like it is doing more than it is.
- **[2026-09-24 fix] A suppressed metric now says so.** The cadence-aware
  floor works as intended on monthly data — each fold scores 12 points,
  under the 30-point `LOW_EVIDENCE_POINTS` threshold, so `coverage_95`,
  `r2_oos` and `skill` are withheld. What shipped was the withholding
  without the explanation: SKILL and COV95 rendered as blank `—` for
  every row on a monthly run, which reads as a broken column rather than
  a deliberate refusal, and the underperform caveat rendered
  `"…, skill —"` mid-sentence, which reads as a missing number.

  Rows now carry `points_per_fold` and `low_evidence`, the cells read
  **suppressed** with the arithmetic in the tooltip (the same convention
  MAPE already used on intermittent series), a note under the table
  states the count and the threshold, and the caveat drops the skill
  clause entirely rather than printing a dash for it. The caveat still
  FIRES when skill is unavailable — `underperforms_benchmark` falls
  through to the MASE test — because a model losing to seasonal naive
  must not go unflagged just because the window was too short to score
  the second piece of evidence.

- **[2026-09-24 fix] The level-shift scan could not tell a break from a
  trend, so every trending series was reported as a structural break.**
  A real 15-year monthly file — smooth upward trend, clean annual
  seasonality, no regime change anywhere in it — came back with
  "Structural break detected in the training history. Models fitted on
  pre-break data may systematically over- or under-forecast…".

  The old statistic was `|mean_after - mean_before| / overall_sd` at the
  best split, thresholded at 1.0. That number does not measure a break.
  A noiseless straight line scores **1.73** on it by construction: its
  best-split mean difference is half its range and its standard deviation
  is `range / sqrt(12)`, so the ratio is `0.5 / 0.289` no matter what the
  slope is. Anything with a trend was past the threshold before the data
  said anything. Measured on the actual file: 1.621, i.e. *less* than the
  straight line it was being compared against.

  The fix fits the parts a forecaster will happily extrapolate first —
  intercept, linear trend, and one dummy per seasonal position where `n`
  affords them — and tests the step on what is left: a sup-Wald (Quandt)
  scan of the t statistic on a step dummy at every candidate split, with
  the dummy residualized against that design (Frisch–Waugh) so the trend
  absorbing part of a real step does not hide it. Every per-split quantity
  stays a prefix-sum lookup, so it is still O(n) — the 300k-row regression
  test runs in 0.13s.

  Detection now needs both halves of the claim: `sup|t| >= 3.0`
  (distinguishable) **and** a step of at least 1.5 residual standard
  deviations (material). The magnitude half is what keeps a mean-reverting
  AR(0.8) series — whose wandering is statistically significant but small
  — from being announced as a regime change. A degenerate guard returns
  "not detected" when trend + seasonality reproduce the series exactly,
  where the ratio would otherwise be 0/0.

  Verified live end to end, not just in unit tests: the uploaded file now
  reaches step 10 with "no anomalies flagged" and step 19 with an empty
  warnings list, while the same file with a +250 step spliced in at
  2017-07 is flagged at exactly `2017-07-01` with an estimated step of
  244.19 and the warning banner restored.
- **[2026-09-24] How much history a saved model needs is now stated, not
  discovered.** `min_history_rows` — the longest target lag the model
  reads, the longest rolling window plus the horizon, two full seasonal
  cycles, whichever is largest — has always been computed at export
  (`app.py:_min_history_rows`) and enforced inside the bundle
  (`inference.py:check_history`, which refuses rather than filling every
  lag from the frozen medians and returning a plausible number built on
  nothing). It was never displayed. The only way to learn that a model
  read 36 periods back was to upload 31 rows and read the refusal.

  It is now saved into `meta.json`, shown as a HISTORY column on the
  saved-model table and in the sentence above the dropzone, and repeated
  on the landing page beside each model. A model saved before this change
  has no such key, so `registry._min_history_rows` reads the number back
  out of the bundle's own `preprocessing.json`; a damaged bundle leaves it
  unknown rather than breaking the list.

  The upload response also carries a `history` block comparing the file's
  row count against the requirement. That one **warns and does not
  refuse**, deliberately: the bundle counts periods *after* reindexing
  onto the calendar grid, so a gappy file can carry more periods than it
  has rows, and refusing on the raw count would refuse files that would
  have run. The bundle stays the authority; this is a heads-up with the
  caveat stated in the message.
- **[2026-09-24] A landing page: train, or predict.** Opening the tool
  dropped you onto step 1's dropzone, and the only route to a saved model
  was a rail entry sitting under 34 steps you had not done. The two things
  this tool does are now the two things on screen, with the step rail
  hidden there (34 steps nobody has started is furniture, not navigation).

  Every number on it is read off real state — `PIPELINE` for the phase and
  step counts, the model store for the saved-model count, names and their
  history requirements — so the copy cannot drift away from what the app
  does. The hero figure is generated by the same trend + seasonality +
  forecast-fan arithmetic the charts use and is drawn with the same
  tokens, so it is the product rather than stock art, and it is correct in
  dark mode for free. The brand in the rail goes back to it, as does
  `← Start` on step 1.
- **[2026-09-24] Predict is three screens, not one scroll.** Model choice,
  the upload with its two gates, the run controls and the forecast all
  lived on screen 40. By the time a forecast came back, the chart sat a
  page and a half below the table you started from, and the column check
  for a file you had already replaced was still in the middle of it.

  Screens 40 (saved model) → 41 (new data) → 42 (forecast) now take one
  step each, with a step strip above the card and the same three entries
  in the rail. Forward is gated on the previous step's own state
  (`predictReach`): 41 needs a picked model, 42 needs an upload whose
  column check passed — so the run screen cannot be reached with a file
  the gate refused, in the UI or by clicking the rail. The gate is still
  enforced server-side as well; a check only the browser runs is not a
  check.
- **[2026-09-24] Landing page, second pass.** Each card now carries the
  route's real steps — the predict card's three are generated from
  `PREDICT_STEPS`, so they are the screens themselves rather than a
  description of them — and a closing band states three things the code
  actually does: it runs locally and the file never leaves the machine,
  the bundle (not the chart) is the deliverable and what is in it, and
  that wrong columns, the wrong cadence or too little history produce a
  refusal instead of a plausible number.
- **[2026-09-24] The forecast chart shows the history it was made from.**
  Three points on their own have no scale: whether 1764 continues the
  series or breaks it is the whole question, and the chart left it
  unanswered. The predict response now carries a `history_tail` — the last
  `HISTORY_TAIL_POINTS` (8) observed periods — and the chart draws it
  before the origin, with the forecast and its 95% interval after.

  The tail comes from the bundle's **own** `build_history`, run in the
  extracted bundle directory: the same date parsing, the same
  duplicate-timestamp aggregation, the same calendar grid and the same
  stored clip bounds the forecast ran under. Reading the uploaded CSV in
  the app instead would plot something subtly different (raw duplicate
  rows, no grid, unclipped outliers) and label it as the model's history.
  It is best effort: if the tail cannot be built the forecast still
  returns, and the chart draws what it did before.

  Both series are indexed into the **union of their dates**, not laid end
  to end. Concatenating them was a real bug, caught on `frozen` mode with
  an extended file: the origin is held at the training end, so the
  forecast starts *before* the end of the uploaded history, and end-to-end
  ordering drew it to the right of actuals that happened after it — the x
  axis read "Nov · Apr · Mar". Now the forecast sits over the actuals it
  is predicting, which is the point of frozen mode. The connector between
  the last observed point and the first forecast point is drawn only when
  the forecast really does start in the next period.
- **[2026-09-24] A theme switch, defaulting to light.** Dark mode existed
  but was reachable only by changing the OS setting: the tokens lived in
  `@media (prefers-color-scheme: dark)`. They now live in one
  `:root[data-theme="dark"]` block — one copy, nothing to drift — and the
  app sets that attribute on load from `localStorage`, defaulting to
  light. The toggle sits at the foot of the rail and beside the brand on
  the landing page, and it says what pressing it will do rather than what
  is on now. Storage is wrapped: in a private window the choice simply
  does not persist, which is not a failure.
- **[2026-09-24] The chart's history length is a control, and the plot
  answers on hover.** How much context to draw is a reading preference,
  not a constant: `history_points` (5–20, default 8) rides with the
  forecast request, and the slider on the forecast screen redraws through
  a separate `POST /api/models/<id>/history` rather than re-running the
  forecast — in `refit` mode a re-run re-estimates the model's parameters,
  which is a great deal of work to change how much history is on a chart.
  The forecast itself is untouched by the slider: same origin, same
  numbers. Out-of-range values are clamped rather than refused, since this
  decides how much context is drawn and nothing about it is worth failing
  a forecast over.

  `lineChart` takes `hover: true` and carries its geometry and its plotted
  values into the DOM, so the readout reports what was actually drawn
  instead of recomputing a second version of it. Hovering gives the
  period, each series' value and — inside the forecast — the 95% interval
  at that point. The hover rule is solid so it is never mistaken for the
  dashed forecast origin it slides across, and the tip flips to the other
  side of the pointer near the edge rather than parking on top of the dot
  it is explaining. It is a convenience, not the only route to the
  numbers: every chart with hover has the same values in a table under it,
  which is what a keyboard or a screen reader gets.
- **[2026-09-24] "cadence mismatch" was blaming the wrong thing.** A user
  appended a forecast row to their training file, re-uploaded it, and got
  *"this bundle was trained on monthly data (≈28 days), but the supplied
  file steps by 1 days"* — on a file that is unambiguously monthly.

  Reproduced exactly. The file had been re-exported day-first
  (`01-02-2010` for 1 February), and the bundle reads dates with the field
  order recorded from **training** (`schema.date_field_order`), which was
  month-first. So `01-01, 01-02, 01-03…` parsed as 1, 2, 3 January:
  twelve monthly periods became twelve consecutive days, and the cadence
  check — correctly — refused. The refusal was right; the message named
  the symptom, not the cause, and the fix it implies (resample your data)
  is not the fix that works (rewrite the dates).

  Both ends now say which it is. `registry.date_check` reads the uploaded
  dates the way the bundle will, re-reads them with the field order
  flipped, and compares both against the trained cadence — so the data
  screen carries a third banner beside the column and history checks,
  before Run is pressed. A run that still fails on cadence gets the same
  diagnosis attached as `hint`, which matters for bundles exported before
  today. And `inference.py`'s own `check_cadence` now takes the raw column
  and appends the same explanation, so a downloaded bundle run from the
  command line says it too.

  One honest limit, kept in a test rather than papered over: for a model
  trained on **daily** data this confusion is undetectable — day-first
  monthly dates read month-first are a perfectly good daily series.
  Writing dates as ISO `yyyy-mm-dd` is the only real defence, which is
  what every message here says to do.
- **[2026-09-24 fix] A fully ambiguous date column was never given a
  second reading.** Follow-up to the cadence report above: the user's
  training file was day-first, so the question became what the *ingest*
  path does with `01-02-2010`.

  `_field_order_hint` reads the order off the digits and returns None when
  no row settles it — which is every row of a first-of-month series. The
  fast path then returned "mm/dd" without scoring the other reading,
  because nothing had failed to parse. Measured: a 180-row monthly file
  written day-first came out as `2010-01-01 .. 2024-01-12`, the cadence
  probe called it **daily**, and a model would have trained on that with
  nothing on screen saying so.

  `_resolve_date_column` now distinguishes "not an ambiguous format at
  all" (ISO — keeps the fast path, which matters: `dayfirst=True` is ~100x
  slower on large columns) from "ambiguous, with no tiebreaker", and
  scores both readings for the latter. The score is `_calendar_regularity`
  — the evenness of the *distinct* timestamps — not `_score_date_parse`,
  whose monotonicity term is meaningless here: with group keys the column
  is many series concatenated and the same date repeats per series, so
  arrival order says nothing. The decision is made on a 5,000-row sample,
  then the column is parsed once. Same file now: `dd/mm`, monthly, 0.02s.

- **[2026-09-24 fix] pandas applies `dayfirst=True` to ISO-8601 too.**
  Found while verifying the above: `pd.to_datetime("2010-02-01",
  dayfirst=True)` returns **2 January**. So a bundle trained on day-first
  dates misread the one format that cannot be ambiguous, and the advice
  "write the dates as ISO" — which the new cadence message gave — was
  wrong for exactly those bundles.

  `read_dates` in the bundle and `_median_step` in the app now parse
  year-first input as year-first whatever order is stored, with a tripwire
  test asserting the pandas behaviour so the exemption cannot quietly
  become dead weight. Verified across all six model/file combinations: a
  bundle exported after this reads both a day-first and an ISO file and
  returns the identical forecast.

- **[2026-09-24] The upload's date verdict comes from the bundle, not from
  a copy of its rule.** `date_check` runs the bundle's own `read_dates` in
  the extracted bundle directory and reports what *it* does, falling back
  to a local mirror only when the zip cannot answer. This matters for
  bundles exported before the ISO exemption: they really do refuse an ISO
  file, and the upload screen now says so instead of passing it and
  letting the run fail. All six combinations agree, old bundles included.
- **[2026-09-24 fix] The history slider asked the server for something it
  already had.** Reported as `Request failed (405)` when the control moved
  — a server older than the page, with no `/history` endpoint, under a
  frontend that had one.

  The endpoint was the wrong shape for the job. The forecast run now asks
  for the widest history the control can show (`HISTORY_POINTS_MAX`, 20)
  once, and every slider position below it is a slice of what is already
  in hand: instant, no request, and nothing left to fail. Verified live —
  moving between 5, 9, 12 and 20 makes **zero** API calls. `/history`
  stays as a fallback for a result fetched before this, and when it does
  fail it now says the forecast is fine and only the context could not be
  widened, rather than reporting an HTTP status against a forecast that
  did not fail.
- **[2026-09-24] Roadmap for steps 36-38** — see `ROADMAP-36-38.md`. Short
  version: step 36's arithmetic (bias-corrected mean, naively inverted
  bounds, trend replayed from stored coefficients and never refitted) is
  already implemented and matches the specification; what it lacks is a
  screen showing the chain. Steps 37 and 38 both need state that outlives
  a session, which the tool has never had, so the roadmap starts there.
- **[2026-09-25 fix] The lag-collision caveat named a lag the run did not
  have.** It read *"h ≈ m — the lag set would collapse, so it was widened
  deliberately (m/2, 4m)"* on every collision, but under the **direct**
  strategy `m/2` is never added: the floor is `h`, and `m/2 < h` whenever
  `h == m`, so a direct run only ever gains `4m`. Measured on h = m = 12,
  direct: base `[12, 24, 36]`, added `[48]` — not `[6, 48]`.

  The features payload now carries `lag_plan` (`strategy`, `floor`,
  `base`, `added`, `final`), built from a shared `base_target_lags` so the
  screen and `target_lag_plan` cannot drift apart, and the caveat states
  the run's own numbers: which lags collapsed, which were added, and —
  for a direct run — that half a cycle is below the floor and cannot be
  used. Verified live at h = m = 12.
- **[2026-09-25 fix] A quarterly model could never forecast.** The
  cadence check measured its expected step as `an arbitrary date + one
  offset`, and the anchored aliases measure the distance to the *next*
  anchor: from 2024-03-04 a quarterly offset lands on 1 April and reports
  **28 days**. The accepted band was therefore 14–42 days while real
  quarterly data steps ~91, so every correct quarterly file was refused —
  and the screen told the user their quarterly model had been trained on
  "about every 28 days", which is a month.

  Both sides now measure a typical step from a real range
  (`pd.date_range(periods=9)`, median diff): hourly 1h, daily 1d, weekly
  7d, monthly 31d, quarterly 91.5d, yearly 365d. Verified end to end by
  training a quarterly model on 45 years of quarterly data and forecasting
  from it — previously impossible. The band still discriminates: a monthly
  file into a quarterly model is refused, and vice versa.

  Knock-on fix: the day-first diagnosis was also wrong for quarterly data,
  because the flipped reading (91 days) did not fit the broken 28-day
  expectation either, so a day-first quarterly file was reported as a
  plain cadence mismatch. It now reads: *"…step by 3 days — not quarterly.
  Read dd/mm they step by 91 days, which is the quarterly series this
  model was trained on."*
- **[2026-09-25 fix] Step 35 claimed saves that belonged to another run.**
  The "✓ saved as …" line matched on the bundle key, which is
  `<model>::<variant>::<config>` — the same string in every run that fits
  the same family. A model saved from an earlier run therefore appeared
  against a bundle the current run had just built and nobody had saved.
  Saved models now record the `file_id` of the run that produced them, and
  the row matches on it; a model saved before this simply does not match,
  which is the right answer rather than a guess. Verified by running the
  same file twice: the second run's rows claim nothing until they are
  saved, and then only their own name.
- **[2026-09-25] `sample_input.csv` says its dates are ISO.** The bundle
  writes it from the parsed series, so the dates are `yyyy-mm-dd` — and a
  spreadsheet will display them as `dd-mm-yyyy` and write them back that
  way, which changes what the file says. The bundle README now states
  this where the file is described.
- **[2026-09-25 fix] Prophet forecast one date and labelled it another.**
  A user appended the model's own 2025-01-01 forecast to their quarterly
  file and asked for the next quarter. The answer came back dated
  2025-04-01 with the value 3244.56 — which is the forecast for
  **2025-01-01**. Reproduced exactly against a bundle exported before the
  fix.

  `inference.py`'s Prophet branch called
  `model.make_future_dataframe(...)`, which projects from the model's
  **own history** — i.e. from where training ended. Under `continue` the
  origin is the end of the *supplied* series, and `main()` labels the
  output with `future_dates(...)` off that series. So with any file
  extending past the training end, Prophet was asked for the periods after
  training while the rows were named for the periods after the file: a
  value for one date printed against another, silently, on the default
  mode.

  Only Prophet was affected. Seasonal naive rebuilds its cycle from the
  supplied tail, Croston/TSB re-estimate their rate from it, ARIMA/SARIMAX
  `.append()` the new observations, ETS re-estimates on the extended
  series, and the ML paths call `extend_for_forecast` on it — all five
  forecast from the file's end. `frozen` mode was correct throughout,
  since there the origin *is* the training end.

  Prophet's forecast is a function of `ds`, so the fix asks it for the
  dates actually being forecast. Verified on the reporter's data: the
  appended-row route and a plain two-step forecast from the real data now
  agree to the digit (2025-04-01 → 3277.93), where before they differed by
  a whole quarter. Three stub-based tests pin it: continue asks for the
  periods after the file, frozen still asks for the periods after
  training, and a longer horizon covers every step.

  `--mode refit` on a Prophet bundle now warns that it is not implemented
  for this family — it reuses the stored model and only moves the origin,
  which is what `continue` does. It was silently doing that already.
- **[2026-09-28 fix] The seasonal amplitude was measuring the trend as
  well as the season.** Asked to check steps 17 and 18 on a 15-year
  monthly file, the arithmetic on that file turned out fine — but probing
  the detectors with series whose answer is known found a real bug.

  `assess_seasonality` takes the amplitude as `max - min` of the
  per-position means inside a block, and a trend inside that block lands
  in those means: position 11 sits eleven periods later than position 0 in
  every cycle, so a rising series lifts the late positions. Measured: a
  series whose swing is a true **20% of level** reported 17.6% on a linear
  trend and **13.1%** on an exponential one — and 13.1% is under the 15%
  threshold, so a strongly seasonal series was reported `weak`. That is
  not cosmetic: `strength == "strong"` is what raises the
  intermittent-and-seasonal flag that step 24 routes on.

  Each block is now detrended before its positions are averaged, with the
  slope taken from the **whole-cycle means** rather than a fit to every
  point. A whole-cycle mean contains each seasonal position exactly once,
  so seasonality cancels out of it. A point-wise least-squares line does
  not have that property — a discrete sine is not orthogonal to a ramp, so
  it absorbs about 2% of the swing it is meant to leave alone (a ±100
  swing measured 196.3 instead of 200.0; cycle means return 200.0
  exactly). Verified against four series whose answer is known: a
  constant-amplitude swing now measures constant (abs_cv 0.0000), and a
  20% swing measures 20% on a linear *and* an exponential level.

  On the reported file the verdict is unchanged — additive, strong — but
  the numbers behind it moved: ratios 0.2130/0.1852/0.1665 → 0.2002/
  0.1812/0.1683, and the two spreads the mode is decided from went from
  0.013 vs 0.102 to 0.042 vs 0.072. Still additive, on a narrower and now
  honest margin.
- **[2026-09-28] Two screens asserted more than their numbers supported.**
  The step 17 note read "spread **rises with** level" off the sign of the
  slope alone, so a slope of 0.0029 at p 0.73 — six blocks whose standard
  deviations are flat while their means climb 40% — announced the finding
  the test had just failed to find, with the contradicting p value beside
  it. It now says a slope that is not distinguishable from flat is exactly
  that. And the step 18 chart said "flat means additive, climbing means
  multiplicative", which is true only at the extremes: this series climbs
  *and* is additive. The chart now draws what a purely multiplicative
  series would have done, and names the two spreads the verdict is chosen
  between, so the comparison is visible rather than implied.

  Box-Cox at λ=1 is `y-1`, which the inverse undoes exactly. Forcing the
  transform on a series whose best λ is 1 therefore changes nothing, and
  the screen said only "APPLIED". It now adds that λ=1 is the identity.
- **[2026-09-28] A scenario sweep across every section, and what it
  found.** Probing each stage with series whose correct answer is known,
  rather than reading screens: cadence inference, future dates, horizon
  conversion, intermittency quadrants, outliers, split arithmetic per
  cadence, metrics against hand-computable values, transform round-trips,
  duplicate aggregation, the eligibility gate, seasonal naive, and the
  lag/rolling leakage rules. Most of it held. Three things did not.

- **[2026-09-28 fix] A month-end file lost every value at step 8.** The
  worst bug in this codebase to date. `CADENCE_BUCKETS` names one alias
  per cadence — `MS`, `QS`, `YS`, `W-MON` — and those name a *bucket of
  gap sizes*, not where in the period the observations sit. A month-end
  series (2020-01-31, 2020-02-29, …) buckets as monthly and was handed
  `MS`, whose grid contains none of its dates. Step 8 rebuilds the series
  on that grid: **60 rows of real data came back as 59 rows of NaN**, and
  the "periods inserted" count read −1. The same reindex runs inside every
  exported bundle, so a deployed model would have emptied its own history
  on the way in.

  Month-end, quarter-end, year-end and a weekly file landing on any day
  but Monday are ordinary shapes — financial and inventory data is usually
  month-end — so `anchored_alias` now moves the bucket's alias onto the
  grid the file actually uses, and `grid_covers` refuses any rebuild that
  would not keep the rows (a monthly file dated the 15th matches neither
  MS nor ME; it now keeps its timestamps, gaps unfilled, rather than being
  rebuilt into nothing). Verified end to end: a 180-row month-end file now
  trains (SARIMA, test MASE 0.33) and forecasts 2025-01-31 / 02-28 / 03-31
  — February clamped correctly.

- **[2026-09-28 fix] Forecast dates ignored the series' own anchoring.**
  `future_dates` generated from the cadence alias, so a month-end series
  was told its next periods were 2025-01-01 and 2025-02-01. It now steps
  from the **last observed timestamp** with a calendar offset, which keeps
  whatever anchoring the series has — month ends stay month ends, the 15th
  stays the 15th, Fridays stay Fridays — and every step is measured from
  that same last date, so a month-end series cannot drift off the end of
  the month as it goes (31 Jan + 1 month is 29 Feb, and 29 Feb + 1 month
  would be 29 March, not the 31st).

- **[2026-09-28 fix] The leakage assertion was reading its own display
  labels.** `assertion_holds` compared `train.end` with `test.start` —
  strings, formatted date-only for the screen. On hourly data the last
  train row and the first test row land on the same calendar day, so it
  read "2000-03-21 < 2000-03-21" and reported the leakage assertion as
  **failing on every correct sub-daily split** — while a genuine one-hour
  overlap would have looked identical to it. It now compares the
  timestamps, and sub-daily windows carry the time in their labels, so the
  boundary is legible: `train … → 2000-03-21 19:00`, `test 2000-03-21
  20:00 → …`.

- **[2026-09-28 fix] Month-end forecasts were only right by accident.**
  The note above says stepping from the last timestamp "keeps whatever
  anchoring the series has". For month end that was true only when the
  file happened to stop on a 31st, where pandas' clamping put the shorter
  months back on their last day by coincidence. A file stopping in a
  **30-day month** forecast off its own grid: `2024-11-30 +
  DateOffset(months=1)` is 2024-12-**30**. Found by rolling a forecast up
  to quarters, where a bucket labelled 2024-12-30 is visibly not a month
  end. April, June, September and November all land this way, and so does
  a leap February (29 Feb + 1 month = 29 March). `future_dates` now
  detects an end-anchored series the same way `anchored_alias` does — the
  share of timestamps on a period end, against `ANCHOR_SHARE` — and uses
  `MonthEnd` / `QuarterEnd` / `YearEnd`, which roll to the end of the
  target period by definition. Period-*start* files are untouched.

- **[2026-09-28] Reading a forecast at a coarser cadence.** An hourly
  forecast can be read as days, weeks, months, quarters or years; a
  monthly one as quarters or years. The reverse cannot be done at all, so
  the control offers the model's own cadence and everything above it, and
  "drilling back down" means returning to a level you came from rather
  than manufacturing one — a monthly model holds no information below a
  month, and splitting its number thirty ways would invent a shape it
  never estimated.

  Four decisions worth recording:

  - **The combining rule is the model's own.** Step 7's duplicate-
    timestamp aggregation travels in the bundle's `preprocessing.json`
    and is now surfaced on the model record (`registry.target_aggregation`,
    read from `meta.json` since today and out of the bundle for anything
    saved before). Units are summed, a rate or a price is averaged —
    summing a rate would be nonsense, and the tool should not have to
    guess which kind of series it is holding.
  - **History and forecast roll up together.** Rolling them separately
    made the bucket the forecast starts in — usually a quarter holding two
    observed months and one forecast one — read as a quarter total of a
    single month. Such a bucket is now a real total, marked *mixed* with
    the split shown.
  - **The 95% band is not drawn above the native cadence.** Quantiles do
    not add. Summing the bounds assumes the errors move together, adding
    them in quadrature assumes independence, and the two disagree by more
    than the band is worth. The point forecast rolls up; the interval
    stays at the level it was estimated at.
  - **Partial buckets are decided by the calendar, not by counting.** A
    quarter is partial when the native period just outside the data would
    have fallen in it. Counting rows fails on both ends of the real cases:
    a month-end series is not partial for having 28 days in February, and
    a weekday-only daily file is not missing its weekends. So the test
    steps one native period out — with `MonthEnd`-style calendar
    arithmetic, and skipping weekdays the file never uses — and asks which
    bucket that lands in. Only the first and last bucket can be partial;
    the series is on the model's grid in between.

- **[2026-09-29 fix] A business calendar forecast onto Saturdays.** The
  daily counterpart of the month-end bug, and found the same way: rolling
  a weekday-only daily forecast up to weeks produced a week holding
  **seven** daily periods, when the file has never contained anything but
  Monday to Friday. A Monday-to-Friday series buckets as daily — its
  median gap is one day — and `future_dates` stepped a plain day from its
  last Friday, putting the forecast on 28 and 29 December 2024, a Saturday
  and a Sunday. Those are dates the series never held, the model was never
  fitted on, and the roll-up then counted as real periods.

  `future_dates` now reads the weekdays a daily file actually uses and
  steps along them, so a Friday is followed by the next Monday. It is not
  hard-coded to Mon–Fri: a file that only ever lands on Mondays,
  Wednesdays and Fridays keeps that pattern. A weekday has to be absent
  across four weeks of history before its absence is read as the shape of
  the calendar rather than as a gap — ten weekdays span eleven days, and
  that a Saturday has not appeared yet is not evidence that Saturdays
  never appear.

  Known gap: the same shape exists for **hourly** data restricted to
  business hours, which would forecast into the night. Not fixed here,
  because there is no hourly business-hours case to verify it against.

- **[2026-09-29 fix] A file mixing two date formats could not be opened at
  all.** A legacy daily export wrote most rows `2021-01-03` and some
  `04/01/2021`. pandas infers ONE format from the first value, so the
  single-format parse scored **0.33** — and the retry under
  `format="mixed"` was gated at `0.5 <= rate`, so it never ran. A column
  literally named `date`, every value of which parses, was suggested to
  the user as **Ignore**, `date_column` came back `None`, and the wizard
  could not proceed. The retry is now decided on the 200-row sample
  instead: the full mixed pass runs when nearly every sampled value parses
  under it, which keeps the cost off columns that were never dates.

- **[2026-09-29 fix] ISO rows in a day-first file were read day-first.**
  The worse half of the same file. pandas 3 applies `dayfirst=True` to
  ISO-8601 strings as well, so `2021-04-01` came back as **4 January**.
  The exemption existed, but required the WHOLE column to be ISO — which
  is the easy case. A column mixing the two shapes failed that test and
  had the day-first reading applied to the one format that cannot be
  ambiguous: several hundred values moved onto the wrong date, `1350`
  unique timestamps where the file holds `1411`, and **122 invented
  duplicate rows** that step 7 then silently aggregated away. Nothing on
  screen said any of it had happened.

  The exemption is now per ROW, in both `clean.py` and the bundle's
  `read_dates` — year-first rows parse year-first, the rest take the
  column's field order. The two shapes coexisting in one column is the
  whole reason the exemption is there.

- **[2026-09-29 fix] A 0/1 flag was summed across duplicate timestamps.**
  The promo column on the same file carried `0`, `1`, `NULL`, `N/A` and a
  bare `-`. `try_boolean_series` counts distinct values before deciding,
  and the missing markers counted: three distinct values failed the `<= 2`
  gate, so the column stayed numeric and step 7 gave it `sum`. A day
  holding two `promo=1` rows came out as **`promo = 2`** — a value a
  binary indicator cannot take, handed to the model as a regressor.

  A column's missing markers do not change whether it is a flag. The gate
  now allows for the spellings and strips them before judging the
  vocabulary, so promo is coerced to boolean and aggregated with `max`,
  while `value` still sums (two sales records on one day really are two
  sales). The numeric coercion's own `_NULL_TOKENS` is deliberately left
  alone: there a bare `-` is a genuine parse failure and the count of them
  is reported.

  Not bugs, checked and recorded: `-999` sentinels land in the outlier
  step rather than a sentinel detector (there isn't one); and the gradual
  2023 dip is not reported as a structural break, which is correct — the
  sup-Wald test looks for a permanent shift in level, and this series
  returns to where it was.

- **[2026-09-29 fix] A single timezone-bearing stamp was a 500 on upload.**
  One `2024-12-31T00:00:00+05:30` among 1440 naive stamps makes
  `pd.to_datetime(..., format="mixed")` raise `Mixed timezones detected` —
  and it raises *through* `errors="coerce"`, so it reached the user as a
  server error rather than as an unparsed column.

  The offset is now stripped and the wall clock kept. Normalising to UTC
  would be worse than useless here: those rows would move to 18:30 the
  previous day while every other row sat at midnight, turning a clean
  daily grid into something the cadence probe reads as irregular, and
  moving the last row of the file into the previous year. The date a row
  is about is the date it is written with.

  The first version of the regex ate the YEAR off every `01-02-2021` —
  `-20` then `21` reads as an offset — and failed seven existing tests. It
  now requires a `:mm` immediately in front, i.e. a real clock time.

- **[2026-09-29 fix] A flag spelled more than two ways became a group
  key.** `Promo_Flag` carried `0`, `1`, `N`, `Y`, `no`, `yes`, `TRUE`,
  `FALSE` and a bare `-`. Every one of those is in the boolean vocabulary,
  but the gate allowed at most TWO distinct spellings — so the column was
  read as a 9-valued categorical and suggested as a **group key**, which
  would have shredded one series into nine. The vocabulary check already
  says what a boolean is; the cardinality cap is only there to keep the
  check cheap, and it now allows for the spellings.

- **[2026-09-29 fix] The tool claimed a date order it had already found to
  be contradictory.** A file carried **97 rows that can only be day-first**
  (`21/01/2021`) and **82 that can only be month-first** (`01/23/2021`).
  `_field_order_hint` detected exactly this and returned None so the
  scorer could pick one — and the note shown to the user then read
  `mm/dd chosen (monotonic, consistent spacing)`, claiming a consistency
  the column demonstrably does not have. The damage is real and silent:
  `02/04/2021` at row 92 reads as 4 February where the row order says 2
  April.

  No single order can be right for such a file, so the tool cannot fix it
  — but it can stop pretending. The note now gives both counts and says
  that any date whose day is 12 or less may be the wrong way round.

- **[2026-09-29 fix] Rows in a minority format were silently dropped.**
  `_parse_dates` falls back to the slow per-row `format="mixed"` only when
  the fast single-format parse fails on more than 5% of rows. Below that
  it returned the fast result unchanged — **with the failures left as
  NaT**. Sixty stamps carrying a time among 1400 plain dates are 4%, so
  they vanished. The tolerance exists to keep the slow path off whole
  columns, which it still does: the failures are now re-parsed on their
  own, so the slow path costs what those few rows cost and the file keeps
  its data.

  Not bugs, checked on the same file: the BOM is stripped, the header is
  found under three junk lines, the `Total,1234567.00` and `End of report`
  trailer rows are dropped, `₹`/`£`/`$`/`1.653e+03`/`  (752.71)  ` all
  coerce correctly, a constant `store_code` and an empty `notes` are
  ignored, `temp c` aggregates with `mean` while `VALUE` sums, and the 38
  unparseable dates — impossible dates, `not a date`, and 26 Excel serial
  numbers — are reported at 2.6% rather than hidden.

- **[2026-09-29 fix] The "lost contact" banner asserted two things it had
  never checked.** Reported from a real session: a run sitting at
  `G · Model · Steps 28–30` showing *"lost contact with the server —
  retrying (1/8) — the run is still going on the server; nothing is
  lost."* for a long time.

  The server had been restarted, so its answer to the very first status
  poll was `404 Unknown file_id` — the upload session and every job in it
  were gone. The UI retried that definitive answer eight times over **106
  seconds**, repeating "the run is still going on the server; nothing is
  lost" each time, and finished with *"The job itself is almost certainly
  still going — use Reconnect to pick it back up"* beside a **Reconnect**
  button whose request 404s identically. Both sentences were hard-coded
  strings; nothing compared them with what came back.

  The retry ladder is there for transport failures — a blip, a sleeping
  laptop, a socket the browser could not allocate — and it is right for
  those. It could not tell them apart from a 4xx because `api()` never put
  the HTTP status on the error it threw. It does now, and a 4xx other than
  408/429 stops at the first reply: the message says the session is gone
  and the file must be uploaded again, and Reconnect is not offered,
  because there is nothing to reconnect to. A server that genuinely does
  not answer still gets the full ladder and still keeps Reconnect, and the
  warning now says "no reply from the server" rather than claiming to know
  the job survived.

  Measured on the same reproduction: 106s to a wrong answer, now 2s to the
  right one.

- **[2026-09-29 fix] The "retrying" banner outlived the poller that raised
  it.** Reported from a real session, and the sequel to the note above:
  the banner sat at *"lost contact with the server — retrying (1/8)"* for
  a long time without ever advancing.

  It was not retrying. Every poll chain opens with a silent guard —
  `if (!state.fitJobId || gen !== pollGen.fit) return;` — taken whenever
  the chain has been retired. `goToPhaseG` clears the job id before
  starting a new run, and both it and `resumePolling` bump the
  generation. A retry queued just before any of that fires, hits the
  guard, and dies without a sound, leaving `state.pollWarning` exactly as
  it was. The banner then stayed on screen indefinitely, frozen at
  whatever count it had reached, with nothing behind it.

  Reproduced before fixing: raise a real failure banner, retire the chain
  the way `goToPhaseG` does, then watch for a minute — **zero further
  status requests, banner still reading "(1/8)"**. That is why it never
  advanced; it had already stopped.

  A chain now owns its banner as `kind:generation` and takes it down when
  it dies — on the guard, and when superseded. Ownership is checked, so a
  dying chain cannot clear a banner a *newer* chain has raised.

  Verified on all four paths: retired chain (banner clears), ordinary run
  (results render, no spurious banner, no page errors), server restarted
  (2s, "no longer on the server", no Reconnect), server unreachable
  (ladder climbs, Reconnect offered).

  Worth recording because it was nearly misdiagnosed: background-tab timer
  throttling would produce the same symptom, and was the first
  explanation reached for. It was wrong — this reproduces in a foreground
  tab, with the network panel showing no requests at all.

- **[2026-09-29 fix] A drawing bug was reported as a network failure.**
  Every status poller wrapped BOTH the request and the `render()` that
  follows it in one `try`, whose handler is `pollFailed`. So an exception
  thrown while drawing the screen — a bug in `app.js`, with nothing to do
  with the network — reached the user as *"lost contact with the server"*,
  on a poll that had returned 200.

  The `try` now covers the request alone. The next poll is scheduled
  BEFORE drawing, so a drawing bug can no longer stop the chain, and
  `safeRender()` reports a render exception as what it is: a bug in the
  app, with the run explicitly stated to be unaffected.

  This was reached from a reported session — status polls returning 200
  every two seconds in the server log, the progress line unchanged across
  nine minutes, and the retry counter pinned at exactly `(1/8)`. That last
  detail is the signature: each cycle's success resets the failure count
  to zero and each cycle's render throws it back to one, so the counter
  can never climb. **Recorded honestly: the mechanism fits every symptom
  and the flawed structure is certainly real, but a render exception has
  not yet been reproduced on that file, so the underlying drawing bug — if
  that is what it is — is not yet found.** A frozen progress line is also
  consistent with a genuinely slow SARIMA fit.

- **[2026-09-29] "Stuck at the last step for so long, don't know the
  status" — and the tool had no way to tell you.** Reported on a run
  sitting at `fold 4/4 · SARIMA (35/36 · 97%)` for a long time, with the
  server log showing status polls returning 200 every two seconds.

  Measured before changing anything, because three earlier fixes this
  session had chased the wrong thing:

  - The same file, through the same pipeline on this machine, **completed
    in ~16 minutes** and passed through that exact state in under a
    minute. No hang reproduced.
  - The whole SARIMA search on fold-4-sized data from that file — all 63
    SARIMAX candidates — takes **88 seconds**.
  - The file's seasonal period is **m = 7**, not 365, so the obvious
    pathological case does not apply.

  So the likely answer is the dull one: the run is genuinely slow on the
  hardware it is running on. What makes that indistinguishable from a
  fault is the tool's own fault. `progress_cb` is called once per model
  per fold, and one SARIMA search is 36 model fits — so between two
  progress updates the poller returns the SAME payload for minutes, and
  the screen shows a spinner and a count that does not move. There is no
  way to tell working from stuck.

  `jobs.py` now records when the progress payload last actually changed,
  and `/fit/status` returns `elapsed` and `stalled_for`. Any step running
  longer than 45 seconds says so — "12 min on this step · 31 min for the
  whole run" — and past ten minutes adds that a single model search can
  legitimately take that long, and that leaving the page does not stop the
  run. It does not claim anything is wrong; it makes the difference
  visible at all.

  **Two things left open, recorded rather than guessed at.** The server
  process died silently at 09:36:23 during one of these fits — no
  traceback, which means a native crash or an OOM inside a model library
  rather than a Python exception, since `jobs.py` catches `Exception`. It
  has not recurred across two subsequent full runs. And there is still no
  ceiling on a single fit: the SARIMA search runs up to 36 SARIMAX fits
  per fold origin with no deadline, so a genuinely pathological fit is now
  *visible* but still not *bounded*.

- **[2026-09-29 fix] A drawing failure could leave the page silently
  frozen.** Follow-up to the note above, from a screenshot showing the
  progress line stopped at *"2 min on this step · 22 min for the whole
  run"* with **no banner of any kind**.

  Those counters are computed server-side on every request
  (`elapsed = now - started_at`), so a live poller makes them climb every
  1.5s whatever the job is doing, and a failing poller raises the retry
  banner. Neither was true, which leaves one reading: the poll chain had
  ended and the screen never repainted — the last good frame, frozen.

  `safeRender` set `state.renderError` and then called `render()` again to
  display it. If whatever is broken lives in the shell rather than in one
  card, that second call throws too, the exception is swallowed, and
  **nothing at all** reaches the screen. The `2d0f500` fix made this
  quieter rather than louder: a dying chain now clears its banner, so
  where there used to be a wrong message there is now no message.

  The fallback now writes plain markup straight into the mount, bypassing
  `render()` entirely, so a drawing failure can no longer present as a
  page that has simply stopped.

  Still being established at the time of writing: whether the results
  screen is in fact what throws. A full browser run of the file, with
  `render()` wrapped to capture the stack, is under way.

- **[2026-09-29 fix] THE root cause: `api()` returned `null` from a 200.**
  Found from a browser console trace supplied by the user:

  ```
  Uncaught (in promise) TypeError: Cannot read properties of null (reading 'progress')
      at pollFitStatus (app.js:1460:28)
  ```

  Line 1460 is `state.fitProgress = data.progress`, so `data` was null.
  `api()` parsed the body inside a `try` and swallowed a failure with a
  bare `/* no body */`; if the response was otherwise **ok**, it then fell
  through to `return body` — returning **null from a successful request**.
  Every caller walked into a TypeError on the first property it read.

  A truncated or empty 200 from the dev server under a heavy fit is enough
  to trigger it, and it accounts for both shapes of the symptom reported
  over this session:

  - While the poller's `try` still wrapped everything, the TypeError was
    caught and reported as *"lost contact with the server — retrying
    (1/8)"*. The next poll usually parsed fine and reset the failure count
    to zero, and the one after that threw again — so the counter **sat at
    (1/8) for ever while the server log showed an unbroken run of 200s**.
  - Once that `try` was narrowed to the request alone, the same TypeError
    became an unhandled promise rejection, the chain died where it stood,
    and the page **froze with no banner at all** — progress counters
    stopped mid-run, which is precisely what was reported next.

  A 200 with an unreadable body is a transport problem, so it is now
  raised as one and the existing retry ladder handles it. Each poller also
  refuses a non-object payload rather than dereferencing it.

  Verified by serving a 200 with an empty body mid-run: four polls during
  the corruption with the retry banner climbing and **no uncaught error**,
  then three more polls after the body was restored, banner cleared, run
  still rendering.

  Worth recording honestly: three fixes earlier in this session were aimed
  at the retry ladder and the render path, and none of them was this. One
  of them made it worse, turning a mislabelled-but-recovering failure into
  a silent one. The console trace settled in one line what repeated
  reproduction attempts had not.

- **[2026-09-29 fix] THE backend root cause: the API emitted invalid
  JSON.** Settled by the user's own comparison — `area.csv` trains fine,
  `daily_complex_dirty.csv` dies at the last step.

  Python's JSON encoder writes `NaN`, `Infinity` and `-Infinity`
  **unquoted**. No parser is obliged to accept those and the browser's
  does not: `JSON.parse` throws. So **one** non-finite number anywhere in
  a response made the **whole** response unreadable, and the entire run
  went invisible to the client at the moment it finished.

  ```
  flask jsonify → {"mase":NaN,"skill":Infinity}    ← JSON.parse throws
  ```

  That is exactly the difference between the two files. A clean series
  gives finite metrics everywhere. A series carrying -999 sentinels and
  extreme outliers produces degenerate folds — a benchmark error of zero
  gives `MASE = inf`, an all-zero window gives `sMAPE = NaN` — and the fit
  result could then not be parsed at all. It struck at the end because
  that is when the result payload is attached, and it was persistent
  rather than intermittent because the same unparseable body came back on
  every poll.

  A JSON provider now emits `null` for any non-finite number, including
  numpy `float32`/`float64`, which is already what the screens render as
  an absent metric.

  **This also corrects the previous note.** `api()` returning null from a
  200 was a real bug and the fix stands, but the diagnosis attached to it
  — "a truncated response from the dev server under load" — was wrong.
  The server was not truncating anything; it was reliably sending invalid
  JSON. That frontend fix was treating the symptom, and four of the five
  changes before it were aimed at the wrong layer entirely.

- **[2026-09-29] A runtime log, because none of this was written down.**
  Everything hard about diagnosing the run above came from having nothing
  to read. A screen frozen at `fold 4/4 · SARIMA`, and a server log
  containing only HTTP status lines. Which model was fitting, how long the
  previous one took, whether anything raised, whether the response the
  browser could not parse held a non-finite number — none of it existed
  anywhere. Six changes were made across this session before the cause was
  found, and four of them were aimed at the wrong layer.

  `runlog.py` writes to `run.log` beside the app (override with
  `FORECAST_RUN_LOG`), rotated at 8 MB, mirrored to stderr, and records:

  - **every job**: start, completion with total elapsed, and failure with
    the full traceback — which used to exist only inside the JSON the
    browser fetched, so an unreadable response took the reason with it;
  - **every progress step**, with how long the previous one took:
    `job d3568b419ec1  3/36  fold 1/4 · XGBoost  (previous step took 87.1s)`.
    This is the line that answers "is it stuck or is it slow";
  - **every non-finite value** sent as null, with its path in the payload
    — the exact fault that made whole responses unreadable, which nothing
    named;
  - **every refusal**, with the path that produced it.

  An identical message repeating inside 30 seconds is counted rather than
  written out — a browser left open on a dead session polls a 404 every
  1.5s forever, and unsuppressed that buries everything worth reading.

  `GET /api/run-log?lines=N` returns the tail, so a failed run can be sent
  on without shell access to the machine it ran on.

- **[2026-09-29 fix] Four missing actuals undefined every metric of every
  model.** The runtime log added an hour earlier immediately earned its
  keep:

  ```
  job 1e9831129024 done in 870.1s
  WARNING non-finite values sent as null (494): result.rows[0].mase=nan, …
  ```

  Three things at once. The run **was never hung** — 870 seconds, and it
  finished; every hang theory in this session was wrong. 494 non-finite
  values went out in one response. And `rows[0]`, the benchmark, was
  entirely NaN.

  The cause: every metric used a plain `np.mean` / `np.sum`. This file has
  50 missing days on its calendar grid, **four** of which land in a
  220-point evaluation window — and four NaN actuals made MASE, MAE, RMSE,
  sMAPE, R², bias and coverage undefined for **every model**. The entire
  comparison step 30 exists to produce was silently gone, and the ranking
  metric with it.

  `in_sample_mae_naive` had already been fixed for exactly this class of
  bug, with a comment saying so — but only for MASE's *denominator*. The
  forecast-window metrics were never done. `_paired()` now drops any point
  where either side is missing, so each metric is a true mean over the
  points that exist, and `None` is returned only when nothing is left.

  **And the crash that surfaced it.** `r.mae.toFixed(1)` and
  `r.rmse.toFixed(1)` were the only two metric cells in `app.js` without a
  `!= null` guard. While the API emitted `NaN` those cells got a *number*,
  so `.toFixed` worked and printed "NaN"; once the API correctly emitted
  `null`, they threw and the screen would not draw. The JSON fix did not
  cause this, it revealed it. Both are guarded now, and a row whose every
  metric is absent says **"no score"** instead of showing twelve dashes.

- **[2026-09-29 fix] A numpy bool crashed every response that carried
  one.** Reported from a Windows run on the step 24 features screen:

  ```
  TypeError: Object of type bool is not JSON serializable
      at app.py line 234, in dumps
  ```

  The message reads like nonsense — Python's own `bool` serialises fine —
  because numpy 2 calls `np.bool_` simply `bool`. It was numpy's.

  The fault is in the JSON provider added earlier the same day. It
  unwrapped a numpy scalar with `.item()` and then **threw the result
  away**: `... if isinstance(v, float) else o` returned the *original*
  numpy object for anything that was not a float, so a numpy bool reached
  the encoder untouched.

  It surfaced only now because of an interaction between two changes made
  hours apart. Flag columns began being coerced to a real boolean dtype
  (the `promo = 2` fix), and before that a 0/1 column was `float64` and
  was caught by the float branch. Neither change was wrong alone.

  Every numpy scalar is now unwrapped to its Python equivalent, and
  `pd.NA` / `NaT` — which are neither float nor numpy scalars and have no
  `.item()` — become `null` instead of reaching the encoder at all.

- **[2026-09-29] Prophet, TSB and Croston/SBA tuning: already present.**
  Asked for; checked rather than assumed, and it is implemented end to
  end. `MAX_TRIALS` carries Prophet (20 trials), TSB (36) and Croston/SBA
  (6); `sample_params` has a search space for each; the fitters take the
  parameters; and the names match between `TUNABLE_FAMILIES`, `MAX_TRIALS`
  and what the shortlist emits, so nothing is silently hiding a checkbox.

  Croston/SBA and TSB only reach the shortlist for **Intermittent** or
  **Lumpy** series, so on ordinary continuous data they are absent because
  they were never candidates — not because tuning is missing.

  ARIMA, SARIMA and ETS genuinely are not tunable at step 31, by design:
  their orders and variants are searched at step 29. That rationale is
  weaker than it looks and is recorded as a limitation — step 29 selects
  by AIC/AICc on the training window, while step 31 optimises validation
  MASE. A model whose AIC-best order is not its MASE-best order has no
  route to the better one.

- **[2026-09-30 fix] Switching series left the previous series' forecast on
  screen under the new series' name.** Reported on a 20-series panel
  (5 stores × 4 products): every `series_id` in the dropdown showed the
  *same* forecast at step 34.

  It was not the same forecast for all of them — it was **one** series'
  forecast shown under every name. The heading, the picker and the row
  count all updated; only the numbers did not. And they looked plausible
  enough not to question: 48.29 presented for `S1_P_MILK`, which averages
  **101.8** with recent days of 71–176, when 48.29 is `S1_P_ICE`'s answer
  and that series averages 58.3.

  `changeDeSeries` discards downstream results only for screens 16–19:

  ```js
  if (state.screen >= 16 && state.screen <= 19) {   // step 34 is screen 20
  ```

  Step 34 (refit) is screen **20** and step 35 (bundles) is **21**. Both
  draw the same series picker, and neither was in the range, so switching
  series relabelled the header and left `refitResult` untouched. The
  comment above the guard read "Screens 16-19 all carry a series picker",
  which stopped being true when the picker was added to step 34.

  The backend was never at fault: `_refit_state(session, series_key)` is
  keyed by series and was simply never asked for the new one.

  The range now covers 16–21 and clears the refit and bundle state as
  well, returning to step 28 to fit the newly selected series.

  Worth stating because it is the worst consequence: the export path reads
  the same stale state, so a model **saved** after switching series could
  carry one series' bundle under another series' name.

- **[2026-10-01 fix] The previous series' results stayed on screen while
  the new one loaded.** Asked for as "show a loader while changing the
  series", and the code showed why it mattered.

  `changeDeSeries` set `deSeriesKey` on its first line and called
  `render()` immediately, then awaited `loadSeriesDiagnostics` and only
  cleared the downstream state *after*. So for the whole duration of those
  network calls the previous series' fit, tune and refit tables sat on
  screen **under the new series' name** — the same misreading the guard
  below exists to prevent, for a second or two instead of permanently. On
  a 20-series panel that window is the one chance to take a forecast as
  belonging to the series named above it.

  The clearing now happens BEFORE the awaits, `busy` stays true through
  the transition, and step 28 shows a dedicated loader naming the series
  being switched to rather than falling through to its empty state, which
  reads like the run was lost.

  The screen list is now a named constant, `SERIES_DERIVED_SCREENS`, with
  one `clearSeriesDerivedState()` helper. The previous shape — a numeric
  range written out twice — is what let steps 34 and 35 fall outside it
  when the picker was added to them.

- **[2026-10-02 feature] Known-ahead is now a switch, not just a guess.**
  Asked for as "in exogenous add a toggle switch to include if users
  wants to".

  `classify_known_ahead_columns` reads column *names*
  (`_KNOWN_AHEAD_HINTS` / `_NOT_KNOWN_AHEAD_HINTS`) and defaults to
  excluding anything it cannot vouch for. That default is right and it is
  not an answer: whether `price` is known at forecast time is a fact
  about the user's planning process, not about the column. A retailer
  reacting to a competitor cannot know next week's price; one whose price
  list is set a quarter ahead knows it exactly. The same column, the same
  name, opposite answers — so no heuristic can be the last word, and
  until now there was no way to overrule it. `price`, `temp_c` and `rain`
  were simply unusable, with the screen saying "would need its own
  forecast to use safely" and offering nothing to do about it.

  Each confirmed regressor now gets a switch on the Phase F exogenous
  section. Three states, not two: on, off, and *unset* — the row says
  whether the current value is the user's choice or the heuristic's, and
  a **reset** control hands the column back to the heuristic. Without the
  third state, a mistaken toggle leaves the user pinning a value forever
  with no way back to the default.

  Stored as `features_config["known_ahead_overrides"]` (column → bool;
  absent means "ask the heuristic"), applied in exactly one place,
  `_resolved_known_ahead(session)`, which every phase reads. That matters
  more than it looks: the override has to reach step 19's
  `n_known_ahead_exog` (it moves the feature-count estimate, and with it
  step 20C's obs-to-feature band), Phase F's generation, *and* Phase G's
  `known_ahead_cols` — which is what the fitters are handed and what the
  exported bundle records as `exog_known_ahead`. An override that stopped
  at the screen would show lag features appearing for a column no model
  ever read.

  The switch works in both directions. A column the heuristic *admitted*
  on a name match — `promo_flag` — can be pushed out, which is the case
  for anyone whose promos are decided a week out.

  Turning one on is not free, and the row says so: `inference.py` hard-
  requires a future value for every known-ahead regressor on every
  forecast call ("that is what marking it known-ahead means"), so the
  saved bundle will refuse to run without it. Inside the app the
  unsupplied future values are imputed by the history-fitted imputer,
  the same treatment any other missing regressor value gets.

  `DEFAULT_FEATURES_CONFIG` holds an empty map and `_features_config`
  copies it on every read — a shallow `dict(DEFAULT_FEATURES_CONFIG)`
  hands out the module-level map itself, so mutating it in place would
  have made the first user's choice the global default for the life of
  the process. There is a test for exactly that.

- **[2026-10-02 feature] Phase 1 of panel support: train every series, not
  one at a time.** Asked for as "is there a way to have one single
  model?" — this is not that (a pooled global model is phase 2), but it
  is the half of the answer that was missing machinery rather than
  modelling.

  Everything from step 9 onward was already per-series: `_select_series`
  masks the dataframe to one group and every phase computes from that.
  `fit_results` was already a dict keyed by series. It only ever held one
  entry, because the only way to fill it was to pick a series from the
  dropdown and wait — twenty times for a twenty-SKU panel, with the
  previous series' results discarded on every switch and no screen that
  ever showed two series at once.

  `POST /fit-all/start` loops `_run_base_validation` over every series.
  Deliberately not a new modelling path: same folds, same gate, same
  metrics, so a row in the cross-series table and a hand-run fit of that
  series are the same number. One series failing does not take the rest
  with it — the exception is logged and that series gets a row saying
  why, because a table quietly shorter than the panel leaves the user to
  work out which series went missing, which is the one job the screen
  has.

  `_summarise_series_fit` re-derives the winner with `min(..., key=mase)`
  rather than reading `rows[0]`. `rows` is already sorted that way, but
  inheriting a sort as a claim about rank is how the wrong row ends up
  labelled best.

  **The dropdown is now a viewer, not a trigger.** `GET /fit/result`
  returns what the session already holds for a series, and
  `changeDeSeries` asks before refitting. Before this, switching series
  after a batch run would discard a finished result and spend minutes
  recomputing an identical one. A series the batch already refused is not
  re-attempted either — the summary row says why.

  **A panel no longer auto-fits one arbitrary series on arrival at step
  28.** That is exactly the behaviour the batch replaces: it spends the
  first minutes on one series out of twenty and, because it holds `busy`,
  leaves the "Train all" button disabled for the whole of them. A single
  series has no choice to offer, so it still starts straight away — there
  is a browser regression test for that specifically.

- **[2026-10-02 fix] The series-switch loader now covers every screen.**
  Asked for again as "when selecting from the dropdown show a loader
  until the page gets updated", and the second ask was justified: the
  loader added on 2026-10-01 lived inside `renderScreen16`, so it only
  ever appeared on step 28. Switching series on the profile, outlier,
  eligibility or feature screens left the PREVIOUS series' numbers on
  screen under the NEW series' name for the whole of the reload — the
  same misreading the derived-screen guard exists to prevent, on the
  screens where the numbers are easiest to mistake.

  It is now one branch in `render()`, drawn in place of whatever screen is
  current, and `seriesSwitching` is set for every screen rather than only
  the fit-derived ones. Put there rather than in each screen because a
  per-screen loader is a promise every future screen has to remember to
  keep; this one cannot be forgotten.

- **[2026-10-02 fix] Step 10's column report is scoped to one series, and
  the screen's two halves finally agree.** Asked for after noticing the
  report described the whole file while the chart above it described one
  series.

  `build_column_profiles` was handed `session["cleaned_df"]` with no
  series filter. For the date column and for categoricals that is the
  right answer — `datetime_profile` de-duplicates stamps first, so a
  stacked panel does not corrupt the cadence, and "20 distinct SKUs" is
  only true file-wide. For numeric columns it is a **different quantity**,
  not a coarser one. On this project's own three-series fixture (levels
  100 / 140 / 180, each with a ~6-point spread):

      pooled:      mean 140.2  std 33.3  IQR whiskers [0.3, 279.6] → 0 outliers
      per series:  mean 100.2  std 6.0
                   mean 140.1  std 6.1
                   mean 180.3  std 6.0

  The pooled standard deviation is 5.5× too large because it measures the
  gap *between* series, and the pooled whiskers are so wide that the
  outlier flag can never fire. Nothing downstream reads these numbers —
  every diagnostic from step 14 on is already per series — but a screen
  that says "std 33.3" about a series whose spread is 6 invites the wrong
  cleaning decision.

  `GET /profile/columns` now takes `?series=`. Pooled is still a
  first-class choice, selected with the explicit sentinel `__all__`
  rather than an empty string: `""` already means "the one series" in a
  file with no group keys, and `_select_series` reads it as "give me the
  longest series", so the two meanings cannot share a value without one
  silently becoming the other. The pooled view carries a banner saying
  what its spread is actually measuring.

  One picker now drives both halves of the screen. They used to disagree
  on the same screen with nothing saying so. The chart has no pooled view
  — twenty series overplotted is not a reading of anything — so it stays
  on a real series and the heading names it.

- **[2026-10-02 fix] `analyze_target_over_time` echoed the requested
  series key instead of the one it drew.** `series_key or ""` — but
  `_select_series` falls back to the longest series when the key is
  missing or stale, so on first load the chart drew one series and
  reported `""`, which matches no option in its own picker: the control
  read "series: —" over a chart that was definitely showing something.

  The fallback is now a named function, `resolve_series_key`, that both
  `_select_series` and the two profile endpoints call, so what the screen
  labels is what the screen is showing.

- **[2026-10-02 fix] Step 11 missingness is scoped to one series, and its
  answers are recorded per series.** Same treatment as step 10, for a
  sharper reason: pooled missingness does not merely blur the finding, it
  can hide it. A regressor absent for one series in twenty reads as 5%
  file-wide — "isolated nulls, safe for interpolation" — when for that one
  series it is a total outage and the column is unusable. The test here
  builds exactly that file: `temp_c` is 100% missing for P2, and 33%
  pooled.

  `profile_decisions` becomes `{series_key: {column: decision}}`. This was
  safe to do now precisely because **nothing downstream branches on these
  answers** — they are recorded and read back onto the screen, and
  `grep` for `mark_outage`/`start_after_gap`/`treat_as_missing` finds only
  the definitions. I had told the user this would be the bigger change of
  the two; it is the smaller one, and the reason is worth keeping: a
  decision with no consumer has no migration. Sessions holding the old
  flat `{column: decision}` map still read, as the pooled scope.

- **[2026-10-02 feature] Tune and score across series in one run.** Asked
  for as "allow user to select the series and model in each series to be
  tuned, and score all the selected ones instead of running one by one".

  Two halves. The first is that **the TUNE/SELECT ticks now survive a
  series switch**: `state.tunePlan[seriesKey]` holds them, `applyFitResult`
  restores them instead of recomputing the defaults, and every toggle
  writes back. Without that, building a plan across a panel was
  impossible — switching series reset the ticks and the previous series'
  choices were gone. Restored ticks are filtered against the rows the
  current fit actually has, so a stale key cannot resurrect a model this
  fit does not contain.

  The second is `POST /tune-all/start`, which takes an explicit per-series
  selection — `[{series_key, tune[], carry[]}]` — and loops
  `_run_tuning_and_gate` over it. Explicit rather than "every model
  everywhere" because tuning is the most expensive thing this app does:
  one search is a whole rolling walk per trial, and twenty series of that
  is not a button anyone should be able to press by accident. The
  endpoint applies "tuning implies carrying" itself rather than trusting
  the browser's checkbox logic, since a tuned configuration with no test
  score could never be promoted — accepting the pair as given would store
  a selection that cannot produce a result.

  `_summarise_series_tune` derives the promoted row by the same rule step
  33 uses to pre-tick one: best test MASE among configurations the gate
  did not reject. Derived, not read off a sort.

  `GET /tune/result` completes the pattern `/fit/result` started — after a
  batch run the dropdown shows the step 32 table that exists rather than
  re-running the search to arrive at the same place, which on a tuned
  panel is the most expensive possible way to change screen.

  Verified live on a three-series panel: ticks on P0 survived a switch to
  P1, the plan showed both, one run tuned both, and the winners differed
  per series (SARIMA for P0, ETS for P1).

- **[2026-10-02 fix] Shell layout: a wider rail, a content pane that fills
  the window, and the forward button in one place on every screen.**

  `--rail-w` 252 → 300px, so the longer step labels stop wrapping.

  `.wizard` loses its max-width. It was 840px, widened to 1240px on the
  table-heavy screens by a `.wide` class. Most screens here ARE tables —
  a 14-column fit table, a 20-row series table — and they were the ones
  paying for a cap chosen for prose. The cost, stated rather than
  designed around: body copy on a very wide monitor is a long line. It
  sits inside callouts and cards that carry their own width, so the
  tables get the room.

  **The forward button.** It used to ride the end of the content, so it
  landed wherever that screen happened to finish. Measured across 22
  screens at 1800×900: step 1 put it at 343px and step 12 at 900px, a
  684px jump between adjacent screens.

  Sticky alone fixes only half of that — it pins the footer once the
  content is taller than the window, and a short screen still ends where
  it ends. So the shell is a flex column: the last card grows into
  whatever height is left and its footer is pushed to the bottom of it,
  while tall screens keep the sticky behaviour. The sticky `bottom` is
  `calc(var(--s8) + var(--s4))` — `.main`'s bottom padding plus the
  card's own margin — so a long screen and a short one resolve to the
  same line rather than sitting 60px apart.

  Two things had to be scoped carefully. The rule applies to a card's
  LAST foot-row only: several screens carry a second one mid-card (the
  skipped-phase and fallback branches), and sticking those as well would
  leave two bars fighting for the same edge. And 11 foot-rows carried an
  inline `style="margin-top:12px"`, which beat the stylesheet's
  `margin-top: auto` and left those screens' buttons unpinned — step 28
  sat at 398px while everything else was at 839px. The inline copies are
  gone; `.foot-row` already has its own margin.

  Measured after: 1px spread across all 22 screens, on a panel file and
  on a single-series file alike. The landing page is excluded (`body:not
  (.at-home)`), and the narrow-window rail still collapses to a strip.

- **[2026-10-02 feature] Every screen that carried a series dropdown is
  now a table.** Built from a mockup the user reviewed first, which is
  why the panels hold the existing screens rather than summaries of them.

  `renderSeriesTable` is written once and shared. The alternative — each
  screen growing its own — is how twelve screens end up with twelve
  slightly different ideas of what a series row looks like. `isPanel()`
  keeps a single-series file on its existing screen: a one-row table
  wrapping the only content there is would be a click to reach something
  already on screen.

  Three summary endpoints feed the rows: `/diagnostics/summary`,
  `/eligibility/summary`, `/features/summary`. They carry only what a ROW
  needs — opening a series still calls that series' own endpoint for the
  full screen, so there is one definition of each statistic and the table
  cannot drift from the panel it expands into. Every summary reloads when
  anything changes what its row claims.

  **Steps 32 and 33 are one screen.** They were the same table twice: the
  gate's verdict, then the same rows again with fewer metrics and a
  checkbox. The KEEP control and the `enable` override now sit in the
  same rows as the val/test MASE, the margin and the verdict.
  `renderScreen19` is deleted (100 lines); screen 19 routes to 18 so a
  stale link lands on the merged screen. Its duplicate `back-to-19`
  handler went too — in a switch the first match wins, so the second copy
  was dead code that would have come back to life if the first were ever
  removed.

  **Step 34's primary button is "Refit again".** Changing what is kept
  and re-running is the loop that screen is for; exporting belongs to 35
  and sits beside it as a link. `GET /refit/result` completes the pattern
  `/fit/result` and `/tune/result` started — opening a row shows the
  refit a series already has rather than starting another one, which on a
  panel is the most expensive possible way to change screen.

  **Step 13 is the one screen with no open control.** Provenance has
  exactly one decision per series, so the two pills sit in the row; an
  expander would be a click to reach a single button. Its bulk setters
  touch only undecided series — one that overwrote a deliberate answer
  would be a trap, not a shortcut.

  Verified live across four browser walks: steps 10, 11, 13, 14–18,
  19–21, 22–27, 32–33 and 34, on a three-series panel and on a
  single-series file.

- **[2026-10-02 design] `open` is a dialog over a blurred page, and the
  type scale comes up.** Both taken from a reference mock the user
  supplied (`StarHealth_Copilot_Mock_6_1_3.html`) after reporting that
  the tool "seems too zoomed out and fonts are small".

  **Type.** Body text is 15px on the mock's own Segoe UI stack
  (`'Segoe UI', system-ui, …`), with 25px display, 18px title, 14px
  small, 12.5px micro and a 14.5px rail. The Inter webfont import is
  gone — nothing used it once the stack changed, and it was still being
  fetched. IBM Plex Mono stays; the numbers are still monospaced.
  Radii came down to 6/9/14px, which is the mock's.

  **Rail 236px, content fills the window.** 300px was tried first and
  was wider than the longest step label needs; 236px is the mock's and
  leaves the content pane everything else (1500px of an 1800px window).

  **`open` raises a dialog, not an inline panel.** Two reasons it is
  better here than an accordion. The panel is a whole screen — a split
  bar, charts, decision tables — so expanding one pushed every other
  series out of view and lost the comparison the table exists for. And a
  dialog can carry its own stepper, so twenty series can be walked with
  `next series →` rather than closing and reopening once each. The scrim
  is `blur(12px)` over a 38% wash, which is the mock's treatment: the
  page stays legible as shape and unreadable as text. The row behind
  stays highlighted, so which series is open is never in doubt. Escape
  and a click outside close it; a click inside does not; the page behind
  is locked against scrolling while it is up.

  **A one-series file keeps its old screen — no table, no dialog.** This
  was briefly the other way, and the user asked for the previous version
  back. The reasoning holds: on one series the table is a single row and
  a click to reach the only thing there is, and the dialog is a second
  click to leave it again. `isPanel()` is `> 1` again. What the detour
  left behind is `scopeIsRow()`, which names the pooled-vs-series
  comparison the two profile tables both make.

  **Screens now arrive with nothing open.** `openSeriesFor` defaulted to
  the globally-selected series, which was right while the panel expanded
  the row inline and wrong the moment it became a dialog: you landed on
  step 10, and on step 11, behind a popup you had not asked for.
  `loadProfileMissingness` was setting the same thing explicitly and was
  changed with it.

  **Steps 34 and 35 had to be restructured, not just restyled.** Both
  passed `body: () => ""` with `ready: false` and rendered their real
  content *below* the table, with the row reading "refit below". As an
  accordion that was coherent. As a dialog it was a spinner that never
  resolved, over a screen whose content was behind it. The refit table
  and the bundle table — including the save boxes and the save banner,
  which should appear where the button was pressed — are now the
  dialog's body.

  **The dialog carries the screen's own forward button.** The scrim
  covers the footer, so without it every step costs a dismiss before it
  can be advanced. It is the SAME markup in both places, built once per
  screen and passed down as `forward`: two copies would be two chances
  for the dialog to send you somewhere the footer does not, and two
  places to forget the disabled state — step 32's reads "Keep a
  configuration first →" in both until something is ticked. The series
  stepper and the forward button are separated by a rule, because they
  are different moves: one walks the series inside this step, the other
  leaves the step. Step 34's is "To bundles →" rather than its primary
  "Refit again", which re-runs the step instead of moving on; step 35
  has nowhere forward to go, so it carries the download instead.

  Verified live on a three-series panel and on a single-series file:
  blur measured on the scrim, the stepper walked forward and back, the
  dialog body carries the real screen (the target plot, the column
  table), Escape and an outside click close it, a click inside does not,
  the background is locked, the dialog's forward button carries the same
  label as the footer's and actually advances the step (leaving no
  dialog behind and no scroll lock), the single-series file draws no
  table and no dialog at all, and the rail/body/step sizes were measured
  rather than eyeballed. The one series dropdown left in the app is on
  steps 28–29 and 31, where it is the only way to switch series until
  the batch has been run and its table exists.

- **[2026-10-03 feature] The pooled model: one estimator trained across
  every series.** Phase 2 of the panel work. Everything else in Phase G
  fits a LOCAL model per series — its own ETS, its own XGBoost, its own
  folds. That is the right default and it is what a panel of genuinely
  unrelated series needs. But when twenty SKUs share a shape, a model
  that sees all twenty has twenty times the rows to learn it from, and
  the short series borrow strength from the long ones.

  **It is not a parallel pipeline, and that is the whole design.** It is
  a fitter with the same shape as every other fitter, called from the
  same dispatcher, inside the same `_rolling_origin_forecast` walk — so
  it gets identical folds, identical origins, identical validation rows,
  the same per-series naive denominator and the same promotion gate. A
  separate "global pipeline" with its own folds would produce a number
  that LOOKS comparable to the local table's and is not. The project's
  own rule — only under identical fold boundaries is MASE(A) vs MASE(B)
  a valid comparison — applies across model classes too, not only within
  one table.

  **Two leakage hazards, both specific to pooling.**

  *Cross-series lag bleed.* A panel is usually held as one long frame,
  and a flat `shift(1)` on it reads the tail of series A into the head of
  series B. The bug is silent — no error, no NaN, just a model trained on
  a feature that does not exist at predict time. Rather than guard
  against it, the module makes it structurally impossible: every series'
  features are built from that series' own arrays, by the same
  `_build_ml_features` the local path uses, and the matrices are
  concatenated only after they are complete. There is no point in the
  file where a shift could cross a series boundary, because there is no
  point where two series share a frame before their features exist.

  *Cross-series time travel.* Pooling B's rows to predict A is honest
  only if none of B's pooled rows are dated at or after A's forecast
  origin. Every series is cut by DATE at that origin, never by row count.
  On a ragged panel — which `clean` produces, because each group is
  reindexed over its own span — the row counts differ while the dates do
  not, so the date cut is the only correct one.

  **The tests are mutation-checked.** Two deliberate breaks were run
  against them: cutting by row count instead of by date, and not cutting
  at all. The first is caught by 4 tests, the second by 6. The fixtures
  had to be made deliberately ragged to get there — on a balanced panel
  the two cuts coincide, so the first mutant survived until series C was
  given a later start date. A leakage test that cannot fail is worth
  nothing, and on a balanced fixture that one could not.

  `RandomForestRegressor(n_jobs=-1)` turned out not to be bit-
  reproducible — per-tree predictions are accumulated in thread
  completion order, measured noise floor ~1e-16 relative. So the
  end-to-end leakage assertions use `rtol=1e-9`: seven orders above that
  floor, and seven below the smallest leak that could hide, since the
  poison value is 1e9 against a series at level 100. The matrix-level
  test asserts bit-equality, because that one has no estimator in it.

  **Per-series scaling.** Series on different scales cannot share one
  estimator usefully: a SKU selling 10,000 units dominates the loss and
  one selling 12 is noise. Each series is divided by the mean absolute
  value of its own pre-cutoff rows BEFORE features are built, so the lags
  and rolling statistics are already on the shared scale, and the
  prediction is multiplied back.

  **It is excluded from step 17's variance transform,** like the
  benchmark but for a different reason. That transform is fitted on one
  series' train window; applying the target's Box-Cox to its rows while
  the other nineteen stay in original units would stack columns that do
  not mean the same thing. The per-series scaling above is the
  equivalent step for a pooled fit, and it is applied to every series
  alike.

  **Tree family only.** The linear family fits a per-series z-score
  scaler inside the feature builder, so its columns could not be stacked
  across series — the same column position would mean something
  different for each one. Gradient-boosted trees are what global models
  are in practice anyway.

  **It is refit per target series, and that is correct rather than a
  shortcut.** On a ragged panel each series' origin falls on a different
  date, so the set of other-series rows that legitimately predate it is
  genuinely different. One shared fit would have to use the earliest
  origin for everyone and throw away real data — or the latest, and leak.

  **An exported bundle needs no panel.** The pooling is baked into the
  fitted trees, so predicting this series later needs only its own
  features plus the two identity constants it was trained under
  (`series_code`, `series_scale`) — constants, so they travel in the
  model blob rather than requiring the panel at predict time.

- **[2026-10-03 design] Series that share a forecast origin share one
  fitted pooled model.** The first version refit the pooled model once
  per target series. The reasoning was sound — on a ragged panel each
  series' origin falls on a different date, so the set of other-series
  rows that legitimately predate it is genuinely different — but it was
  answering the wrong question most of the time.

  **What actually makes two cutoffs differ.** Measured, not assumed.
  Folds are counted BACKWARDS from the end of each series
  (`validate_end_idx = n - (k-1) * h`), so:

  ```
  different START dates, same END date   -> origins IDENTICAL
  same START date, different END dates   -> origins DIFFER
  ```

  Only a different end date moves the origin. A SKU launched two years
  late has the same forecast origins as one that has always sold, as long
  as both report up to the same day. Ragged starts — new products, new
  stores — are the common real shape and cost nothing; ragged ends only
  happen on discontinued series or a lagging feed, and are usually a
  pipeline artefact rather than a property of the business.

  So the fit is keyed on the cutoff DATE. Every series whose origin falls
  on that date reuses one estimator; a series with an earlier end date
  gets its own. That is not a compromise between the two designs — it is
  exactly correct in both, and on a normally-shaped panel the pooled
  model finally is one model. What it must never become is a single
  forced cutoff across a ragged-ended panel: take the latest origin and
  it trains past an earlier series' origin (a leak), take the earliest
  and it discards real history for every series still reporting.

  **The cache is itself a leakage vector, and is tested as one.** A key
  that omitted the cutoff would hand a model trained up to March to an
  origin sitting in January — the largest leak this codebase could have.
  `test_the_cache_is_keyed_on_the_cutoff` exists for exactly that, and
  the mutation that drops the cutoff from the key is caught by it.
  Three mutants are now run against this file: drop the cutoff from the
  cache key (1 test fails), cut by row count (7 fail), do not cut at all
  (8 fail).

  **Two things had to change to make fits interchangeable at all.**
  Neither is cosmetic:

  - *The feature set is now chosen by the panel, not the target.* It used
    to be whatever the target series selected for itself, which meant no
    two fits could ever be the same model. Columns are now ranked by how
    many series chose them, ties broken by name, cut to the same budget a
    single series would have had. Agreement rather than union, because a
    union of twelve-feature selections across twenty series runs to forty
    columns — a different and much larger model than the budget was set
    for.
  - *The minimum-rows filter applies to the forecast target too.* It used
    to always include the target, which made the matrix depend on who was
    asking. It also reads better: a brand-new series with five rows is
    now forecast BY the panel instead of contributing five rows of noise
    to it.

  `test_a_cache_hit_gives_the_same_answer_as_a_cold_fit` is the one that
  earns the optimisation: sharing must not change the numbers, or the
  fits were never interchangeable and the cache is a silent
  approximation rather than a speed-up.

  **The first version of the panel feature set cost two orders of
  magnitude.** It selected per series and kept what the panel agreed on,
  which is the better answer in principle and was unusable in practice:
  selection is the expensive half of a feature build, the walker visits a
  new cutoff at every origin, and running it on every series at every
  origin took a measured pooled step from 3.4s to 397.5s. It now selects
  on the longest contributing series and uses that set for all of them --
  still independent of which series is being forecast, which is what the
  cache requires, and back to one selection per cutoff. The honest cost:
  the feature set reflects one series' structure rather than a consensus.

  Measured after, on three 200-row series: first series 1.85s, each of
  the other two 0.10s, 2.05s in all against 5.56s if each refitted.

  The panel's own arrays are cached the same way and for the same reason
  — every series' context was rebuilding every series' data, N
  extractions where the data supports one. Cache lifetime is one job,
  created by the runner and passed down, so nothing can change
  underneath it and there is no invalidation rule to get wrong.

- **[2026-10-03 feature] LightGBM, CatBoost, and Optuna.** Three
  additions that are really one: more of the gradient-boosting family,
  offered everywhere the existing ones are, and a search method worth
  pointing at them.

  **LightGBM and CatBoost are full families, not estimator aliases.**
  Each gets its own gate row with its own row minimum, its own random
  and grid search spaces, its own `BASE_PARAMS` entry (so "the base
  config is trial 0" stays enforced by construction), and a place in the
  ranking. Two defaults matter and are easy to get wrong: LightGBM runs
  with `verbose=-1`, because it warns once per fit when a leaf cannot be
  split and a rolling-origin walk turns that into thousands of lines
  about an expected condition on short windows; CatBoost runs with
  `allow_writing_files=False`, or it drops a `catboost_info/` directory
  beside the working directory on every fit — one per origin per fold.

  Bundles pin only the booster they actually hold. A Ridge bundle
  dragging in three boosting libraries it never calls would be a
  reproducibility claim nobody can check.

  **The pooled model's booster is a choice, offered as three rows.**
  `Global pooled · xgboost | lightgbm | catboost` are VARIANTS, not a
  dropdown, so they go through the same tick boxes, the same shortlist
  and the same scoring as every other candidate. Three rows that compete
  beat a setting that silently changes what one row means: the reader
  gets three MASE numbers on the same folds instead of having to re-run
  to compare.

  That created a new way for the pooled cache to be silently wrong — a
  LightGBM request served whatever was fitted first at that cutoff — so
  the estimator joins the cutoff in the cache key, and
  `test_two_boosters_never_share_a_cached_fit` fails on the mutation
  that drops it.

  **Optuna is driven through ask/tell, not `study.optimize`.** That is
  the whole design decision. The existing loop keeps ownership of trial
  0, patience, the timeout and the `Trial` records, and only the source
  of each draw changes — so `best_score <= base_score` remains true by
  construction. Handing the search to `optimize` would have moved the
  stopping rules inside optuna and made that guarantee something to hope
  for. Failed and non-finite trials are told to the sampler as `inf`
  rather than hidden from it; TPE learns from where the space breaks as
  much as from where it works.

  `suggest_params` is a deliberate parallel implementation of
  `sample_params` rather than a shared abstraction: optuna needs the
  SHAPE of each axis (float vs int, log vs linear, categorical) to model
  it, and that information does not exist in a function that only draws
  numbers. The bounds are identical on purpose, so "optuna beat random"
  is a statement about the search rather than about one of them being
  given a bigger box — and a test asserts the two spaces cover the same
  parameters, because parallel implementations drift.

  Missing optuna degrades to random search rather than failing the run,
  and the result records `random` when it does. A screen reading
  "optuna" over a random search would be the wrong kind of graceful.

  The step 31 cost estimate had to learn the new families too: it
  multiplies by the horizon for families that train one model per step,
  and LightGBM, CatBoost and the pooled model all do. Left alone it
  would have under-counted them by a factor of h — the same bug the
  comment above it already warns about.

- **[2026-10-03 design] The model gate: a RUN column, and the pooled
  model as its own row.** Both from the same complaint — dropping a
  series meant opening it and unticking every model one at a time, a
  six-click way to say "not this one".

  **The RUN column.** A tick per series, on the table, no opening
  required. Unticking records an EMPTY selection, which the fit context
  reads as "not running" and reports as such — deliberately distinct
  from never having touched the series, which still means "everything
  eligible". Without that distinction an empty selection produced a
  benchmark-only run that looked like a modelling result.

  Re-ticking restores every eligible row rather than whatever was
  checked before. Remembering a set the user deliberately emptied would
  resurrect choices they cannot see.

  **The pooled model moved out of the per-series gate.** It used to
  appear as three rows inside every series, which put a file-wide
  decision in a per-series place: ticking lightgbm for P0 and catboost
  for P1 reads as a choice and is really a contradiction, because both
  name the same pooled fit. It is now one row, `Pooled across series`,
  alongside the series — the same pattern the profile screens already
  use for their pooled row — and its panel holds the file-wide settings:

  - *which boosters compete*, defaulting to xgboost alone. Each extra
    one is a full additional pass over the panel, so the cost is opted
    into rather than inherited.
  - *whose rows teach the panel*. Unticking a series stops it teaching
    the others its shape — a clearance line, a pilot store — while still
    being forecast. **The series being forecast always contributes its
    own history**, and cannot be excluded from its own model: the
    dispatcher appends it from the walk's own arrays, because the walker
    owns that window and its winsorising. That is also the behaviour
    that makes sense, so the screen says "whose rows teach the panel"
    rather than implying a control it does not have.

  An empty pool is refused by the server rather than silently falling
  back to every series, and the screen re-reads the stored config after
  every change, so what is shown is what was KEPT rather than what was
  asked for. A row still claiming a tick the server rejected would be
  lying about the next run.

  **The pooled model is off until it is asked for, and that is a
  correction.** It first shipped with xgboost ticked by default. Moving
  its rows out of the per-series gate was right, but it meant that
  narrowing a series to one cheap classical model -- the normal way to
  make a run quick -- no longer switched the pooled model off. Every
  panel run silently paid for a full extra pass over the whole file, and
  the obvious control no longer reached it.

  It surfaced as a test suite going from 12 minutes to a projected 2.4
  hours; a user would simply have experienced the app as slow. Found by
  sampling the running process (`py-spy dump`) rather than by reading
  the diff, which put the cost inside `fit_forecast_global` under a test
  that had deliberately narrowed itself to one ETS variant -- the
  contradiction that named the bug.

  The same argument was already written down for LightGBM and CatBoost:
  each booster is a full extra pass, so it is opted into rather than
  inherited. It simply had not been applied to the first one. Five tests
  now hold the line, and both the "runs unasked" and "narrowing no
  longer controls cost" symptoms fail on the mutation that restores the
  old default.

- **[2026-10-03 fix] LightGBM and CatBoost were offered but never
  declared.** They went into the gate, the tuner and the bundle writer,
  and never into `requirements.txt`. On the machine that built them the
  imports worked, so nothing failed here; anyone running from the zip got
  `fit failed: No module named 'lightgbm'` in a results table, next to
  rows that had worked — which reads as a broken model rather than a
  missing dependency. `lightgbm`, `catboost` and `optuna` are now pinned.

  **The gate checks the library, not the fit.** `booster_available()`
  asks `importlib.util.find_spec` at the gate, and a missing library
  disqualifies the row there with the install command in its reason. A
  dependency problem belongs on the screen whose job is to say what may
  compete and why — three screens later, inside a metrics table, is the
  worst place to learn it.

- **[2026-10-03 fix] The pooled model is tunable.** `MAX_TRIALS` is keyed
  by family and the pooled rows all share one family name, so every one
  of them reported `tunable: false` and the TUNE column showed a dash.
  `tuning_family(family, variant)` resolves a pooled row to the space its
  BOOSTER names — the pooling is structure, not a hyperparameter, so
  there is nothing to search over in it. The row still reports itself as
  `Global pooled`; only the space it searches is resolved.

- **[2026-10-03 design] The run labels say what will actually run.** They
  were written when a run could only mean "fit models for each series",
  so with nothing ticked per series and a booster on, the screen still
  offered to `Train all 6 series` — when one model was going to be fitted
  and six forecasts produced from it. The counter walking series is
  honest; "train all 6" was not.

  `runShape()` reads the two selections together and the labels follow:
  `Run the pooled model →` when only the pool is on, `Run everything
  across N series` when both are, and the original wording when only
  per-series models are. The gate's forward button disables itself when
  nothing at all is selected rather than offering to run nothing.

- **[2026-10-03 design] Steps 28–30 are a series table too.** The last
  screen still using a dropdown. The cross-series table and the open
  series' results were competing for the same page: picking a row moved
  the dropdown and revealed the detail underneath, so comparing series
  and reading one of them fought each other. It is now the same pattern
  as every other panel screen — one row per series, `open` for the fit —
  and the series picker that used to sit in that card is gone, because
  the table is the picker.

  Two things that are not cosmetic:

  *The table is built from the series list, not from the batch result.*
  The old one returned nothing until a run had finished, which left the
  screen empty at exactly the moment you were deciding what to run.
  Every series is listed from the start, reading "not fitted yet", and
  fills in as results arrive.

  *Opening a row goes through `changeDeSeries`*, the same path the
  dropdown used, rather than a new one. Everything derived from the
  previous series — the tune ticks, the carry set, the tuning result —
  has to be cleared, or the dialog shows one series' metrics table under
  another's name. That is the one way this refactor could have produced
  wrong numbers instead of a visible break, so the live check asserts
  that stepping to the next series actually moves `deSeriesKey` and
  reloads: measured `'P0' -> 'P1'`.

- **[2026-10-05 fix] Four problems from one set of screenshots.**

  **A single-series file could not leave the model gate.** The worst of
  them, and mine: `runShape()` reads `eligibilitySummary`, which is only
  ever loaded for a panel. On a one-series file it stayed null, so the
  function concluded "nothing is selected", disabled the gate's own
  forward button and stranded the wizard. It now returns early for a
  non-panel — the labels it drives are a panel concern, and everywhere
  else the original wording was already right.

  **Step 13 had two screens.** `renderScreen11`, where the provenance
  decision is actually made, and a row in the prepare table asking the
  same question again. Two screens numbered 13 that could disagree —
  which is what happened: a series with nothing missing read "needs an
  answer" in the table while the decision screen did not even list it.
  Step 13 is out of `PREPARE_STEPS` (the table starts at 14),
  `renderScreen11` is step 13, screen 22 forwards to 23, and
  `stepCardProvenance` is deleted rather than left as dead code that
  would come back if someone re-added a step without noticing.

  **The fit table listed series that were not going to run.** They are
  marked `unticked on the gate` and not openable, with the header
  reading "1 of 4 series in this run" — listed rather than hidden,
  because a table silently shorter than the file is the one thing a
  cross-series table exists to prevent. The control above it said
  "Train all 4 series" over a table saying 1 of 4; it now counts what
  will actually run and disables itself at zero.

  **The pooled model is one row per booster.** `Pooled · xgboost |
  lightgbm | catboost`, each with its own RUN tick and its own `open`,
  because they are three models that compete and every other candidate
  gets a row. The series checklist sits inside each one and is shared:
  the same pool, trained the same way, differing only in the estimator.
  Ticking a pooled row goes through the same RUN column as a series,
  since the gesture means the same thing and a second control for it
  would be a second thing to learn.

- **[2026-10-05 change] The all-series table at 28–30 is drawn only after
  a run.** It used to be there from the moment you arrived, every row
  reading `not fitted yet`, on the argument that a table appearing only
  after a run would leave the screen empty while you decided what to run.
  That argument was wrong on its own terms: by 28–30 the deciding is
  already done — the series were chosen on the gate at 19–21 and the
  models with them — so the pre-run table was not a decision aid, it was
  the same list a third time, and mid-run it sat under the progress card
  as six rows of em-dashes with `open` buttons leading to empty fits.

  `renderScreen16` now has three states. Before any run, the single-series
  screen a non-panel file has always had, under the `Train all N series`
  control — one card, one button, nothing to read yet. During the run, the
  progress card alone. Once `state.fitAll` arrives, the table, which is
  the only state in which its columns have anything in them.

  `renderFitAllTable` keeps its "a row per series, even the ones the batch
  refused" rule — that is about the table never being shorter than the
  file, which still holds — but its "nothing fitted yet" headline is gone
  with the state that produced it. Verified live on `panel_small.csv` in
  all three: `before run · series-tables=0 · open rows=0`, the progress
  card alone mid-run with no table and no per-series card, and `after run
  · open rows=4` with `open` still raising the dialog.

- **[2026-10-05 change] Steps 28–30 rebuilt around what a run produced.**
  Mocked up first — three rounds of it — and only then written, because
  the shape of this screen was the thing in question rather than any one
  control on it.

  **Before a run, one card.** `Train models`, a line saying what the run
  will cover, one button. The old screen put a per-series fit card and a
  `Fit this series only` button here; both are gone. By 28–30 the
  deciding is over — the series were chosen on the gate at 19–21 and the
  models with them — so a second place to choose was a second place to
  disagree with the first. A single series can still be re-fitted from
  inside its own dialog after a run.

  **After a run, two tables, not one.** `Series results` and `Pooled
  model results` are separate cards because their columns do not mean the
  same thing: a series row has ROWS and a WINNER, a pooled row is one
  model with no winner to name and a row count that would be the whole
  panel. Merging them would have meant labelling the headers for
  whichever table mattered more.

  **The pooled table is one row per BOOSTER**, including boosters left
  unticked at 19–21, which are listed greyed rather than hidden — the
  same rule the series table already followed. Its headline is the
  **median** of the per-series MASEs: the mean of 0.80, 0.90 and 9.00 is
  3.57, which describes none of them. `Series it won` counts the series
  where that one pooled model beat everything fitted on that series
  alone, which is the only number that answers whether pooling was worth
  it on this file.

  **Three levels, one dialog.** `open` on a pooled row lists the series
  it was trained on; a series expands **in place** to its model table;
  a model in that table expands again to its folds. A dialog opening a
  second dialog was the obvious alternative and is worse: it is three
  clicks deep and it hides the list the comparison lives in. The inline
  expansion needed `table-layout: fixed` inside a dialog — an expansion
  row spans every column, so under auto layout its nested table sets the
  OUTER table's width and the dialog grows a horizontal scrollbar.

  **A pooled fold reports its pool size.** `6 · 2,124 rows` →
  `6 · 2,178 rows` across four folds: the visible proof that the pool is
  cut by date and grows with the origin rather than being the whole file
  every time. A local row has no such column and must not claim one;
  a test asserts both halves of that.

  **An unticked series is now a choice, not a fixed meaning.**
  `untick_mode` on the pooled config:
  - `score` (the default) — every series still trains the model, so the
    unticked ones keep lending their history to the shared patterns, and
    the ticks say which series this pooled model is *for*.
  - `pool` — the unticked series leave the training matrix. A smaller
    panel and a different model; they still get a forecast from it,
    having contributed nothing to it.

  `score` is the default because it is the weaker claim: it changes what
  the model is judged on, not what it is. This reverses the previous
  behaviour, where unticking always shrank the pool.

  **Known limit, stated rather than papered over:** tuning runs one
  series at a time, so a pooled search still produces one parameter set
  per ticked series rather than one set for the panel. The ticks choose
  which series get one. A single cross-series tuning objective does not
  exist yet; the dialog's foot note says so instead of implying it does.

- **[2026-10-05 fix] Five from one set of screenshots, one of them found
  by measuring rather than looking.**

  **The pooled dialog could not be closed.** `closeSeriesModal` cleared
  `state.openSeries`; the pooled dialog opens from `state.openPooled`.
  Close, Esc and a click on the backdrop all did nothing, so once opened
  it was a trap. Both keys are cleared now, and the live check clicks
  Close *and* presses Esc rather than asserting the button exists.

  **Its TUNE box was locked**, on the argument that one model cannot be
  tuned for one series and not another. The argument was wrong: tuning
  runs per series, so "search this pooled config on THIS series' folds"
  is exactly what the tick means and exactly what the run does. Locking
  it left no way to take the row out of the search from the screen that
  shows it.

  **It listed the series' local models.** ARIMA, ETS and Prophet inside a
  dialog about one pooled model made it read as that series' results. It
  now shows the pooled row and the Seasonal Naive benchmark alone — the
  benchmark because MASE is defined against it, so without it the column
  has no stated zero. The comparison with the locals is the `vs local
  winner` column on the row above, which is where it already was.

  **Folds gained SKILL**, which immediately pushed `Beat benchmark` off
  the right edge of the dialog. Retrimmed, header shortened to `Beat?`,
  and the harness now measures the fold table's right edge against the
  dialog's — it had been checking that the column existed, not that it
  was on screen.

  **The structural-break warning fired on practically every file.** Its
  sup-Wald t assumes independent residuals, and a near-unit-root series —
  most demand, price and traffic data — violates that badly: it wanders,
  and every wander looks like a step. Measured over 250–300 draws a cell:

  | series | before | after |
  |---|---|---|
  | random walk | 98% | 0% |
  | AR(1) φ=.8 | 50% | 0% |
  | AR(1) φ=.95 | 36% | 0% |
  | white noise / trend / seasonal | 0% | 0% |
  | real 3-sd step (true positive) | 100% | 100% |

  An AR(1) long-run-variance correction alone was not enough: it pulls a
  random walk's sup t from 16.4 to 2.77 against a threshold of 3.0, which
  is a coin flip rather than a test, because an I(1) series has infinite
  long-run variance and no finite factor rescues it. The scan now
  declines to run above an autocorrelation guard chosen from a sweep
  recorded in `profile.py`, not picked. That first destroyed the
  noiseless 100→300 fixture — with no noise the residuals left after the
  step are float dust whose autocorrelation reads as a unit root — so the
  correction is skipped when the design plus the step reproduce the
  series.

  Four of the five were reported from screenshots; the layout one was
  found by looking at the render after the assertions had already passed.
  Three separate times this session an assertion reported a failure that
  was its own wording — `inner_text()` returns CSS-uppercased headers,
  and a renamed column is a renamed needle. Matching on text the CSS can
  restyle is the recurring mistake.

- **[2026-10-06 fix] Text painted over the next column, and the footer bar
  floated.** Both reported from screenshots, both invisible to every check
  the harness had.

  **The footer.** `.card > .foot-row:last-child` is sticky, pinned at
  `bottom: calc(var(--s8) + var(--s4))` — 60px above the viewport edge.
  That number was chosen so a short screen and a long one put the forward
  button on the same line, and it does. It also leaves a 60px strip of the
  page showing *below* the bar, so on any screen taller than the window
  one more table row was visible under it and the bar read as an island
  hovering over the content. Measured on the column-roles screen at
  1520×760 with a 12-column file: three rows and a `<select>` painting in
  the strip beneath. Pinned to `bottom: 0`; nothing can show beneath it
  now, and a short screen's footer still lands where it always did,
  because that is where the stuck bar comes to rest at the end of a
  scroll.

  **The dialogs.** `.modal table` was `table-layout: fixed`, added
  earlier to stop an expansion row's nested table widening the outer one.
  Fixed layout gives every column a share of the dialog and refuses to
  widen for its content, so a cell with more text than its share had two
  ways to go and took both: `white-space: nowrap` cells (`.fit-table`,
  `.elig-table`) painted their text straight over the next column —
  `MODEL · VARIANT` measured 78px outside its own 57px cell, which is
  the `XGBoost · detrended` sitting on top of `0.26` in the report — and
  wrapping cells broke mid-word, `Prophet` as `Prophe/t`, `Seasonal` as
  `Season/al`.

  The dialog is now as wide as the content pane it stands in for
  (`min(1180px)` → `min(1480px)`) and the tables lay out automatically,
  like every table outside a dialog. `overflow-wrap` is `break-word`, not
  `anywhere`: `anywhere` also collapses a column's min-content width to a
  single character, which is how an automatic layout produces 40px
  columns of vertical text. The `table-layout: fixed` workaround was
  removed rather than kept: with the wider dialog the expansion row no
  longer widens anything — measured at 1920, 1520, 1280, 1100 and 900px,
  the outer table is the same width with the nested table open as closed,
  and no wrapper scrolls sideways.

  **Why the harness missed it.** The overflow check was
  `scrollWidth > clientWidth`. A `nowrap` cell under a fixed layout does
  not grow, so nothing overflows by that measure — the glyphs are simply
  painted outside the box. The check now ranges over each cell's contents
  and compares the *painted* text rectangles against the cell's content
  box, so text leaving its own cell is a failure whatever the box does.
  Two more checks came with it: a word split across lines inside a cell
  (clustering the range's rects by their top edge, because an inline-flex
  pill yields a box rect and a text rect a few pixels apart and that is
  one line, not two), and content showing below a sticky bar. The walk
  now opens every `open` dialog on every screen and runs all of it at
  four scroll positions, and carries a self-test that puts the pre-fix
  rules back on a real dialog and fails if the detector stays quiet.

- **[2026-10-06 change] Steps 32–33 and 34 are two tables each, series and
  pooled, and the refit walks the whole panel.** Reported as four things
  that turned out to be one: the Phase G tail still worked one series at a
  time while everything before it had become a panel.

  **32 and 33 are one step.** They have been one screen since they were
  merged — the gate's verdict and the decision it drives are the same
  table — but the rail still listed two entries pointing at it, which
  reads as a step that does not exist. One entry now: *Test window &
  select models*.

  **The forward at 31–33 named the wrong screen.** It read "To 34 · refit
  the winners" while its action was `to-gate`, which opens 32–33. It names
  where it goes.

  **The dialog carried two footers.** A panel rendered inside a dialog is
  drawn by the same function that draws the screen, so it brought the
  screen's own sticky `.foot-row` with it — which then floated halfway up
  the dialog over BUDGET and WHAT TUNING MUST NOT TOUCH, offering a
  forward button beside the dialog's own. `.modal-body .foot-row` is
  hidden; the dialog's foot is the one that belongs there.

  **32–33 and 34 are two tables each.** The split is the one 28–30 already
  makes, for the same reason: a series row is the best configuration
  fitted on that series *alone*, and a pooled model is one model serving
  every series with one verdict for all of them. A tick on a series row
  says that series is refit; a tick on a pooled row says that one model is
  refit for every series it covers. Which *configurations* a series
  carries is still chosen inside its own dialog — the row shows how many,
  and leaving it at the recommendation is the common path, resolved
  server-side at refit time so the client never freezes a default the
  server owns.

  The pooled rows are aggregated from the per-series gate tables rather
  than from the panel search, because those rows are what `_resolve_picks`
  reads at step 34 — so the number on the screen and the configuration
  that gets refit cannot disagree. It also means a pooled model that was
  selected at 28–30 and never tuned still has a row; deriving it from
  `panel_tune_results` showed an empty table for that path, since only a
  search writes there.

  **One refit job for the panel.** `POST /refit/start-panel` walks every
  ticked series, adding the ticked pooled configurations to each, and
  stores each result exactly where the per-series job stores it, so `open`
  and step 35 read one shape. Its summary carries no `series_key`, and
  `refit_status` now checks for the key rather than defaulting to `""` —
  without that, finishing a panel refit overwrote the single-series slot
  with a summary the rest of Phase G cannot read.

  Two smaller things fell out. Keep-ticks and gate overrides are now held
  per series (`downloadSelectedBySeries`), because `adoptStoredTune` never
  reset them: walking from one series' gate to the next carried the first
  one's ticks into the second one's table. And `togglePhaseGRow` runs its
  loader even when the row being opened is already the current series —
  after a panel refit it is, with nothing loaded, and the dialog sat on
  "loading…" for good.

  Four things the live walk caught after the tables were drawn, none of
  which any assertion would have: a pooled tick is keyed by booster on the
  screen and by configuration in the refit, so sending the booster was
  accepted and then quietly did nothing — the run finished with the model
  absent from every bundle (the endpoint now resolves either form, and the
  screen sends the key the gate put on the row); step 34 printed
  `ETS · null` because `RefitResult.to_json` calls the field `config` and
  the reader asked for `config_name` — the stub in the test said
  `config_name` too, so both agreed and the test passed; a series row's
  "not scored" note was repeated in the control column, where it is nowrap,
  which pushed the table 120px past its wrapper; and step 35 said
  "bundles ready · 0 bundles assembled" for a series whose manifest had not
  been loaded, because being the current series is not the same as having
  one.

- **[2026-10-07 change] The pooled model gets a feature table, its missing
  metrics, an untick that works, and a search budget of its own.** Five
  things reported together, all of them the same gap: the pooled model was
  a row in other people's tables rather than a thing with its own.

  **22–27 is two tables.** One feature set per series in the first; the
  panel-wide set in the second. They cannot be one table, because a pooled
  model is not N feature sets: `panel_feature_columns` selects ONCE, on
  the longest contributing series, and forces those columns on the rest —
  a model whose columns depended on which series it was forecasting would
  not be one model. So the pooled table is one feature set with a row per
  booster that uses it, naming the series it was selected on and listing
  the two identity columns (`series_code`, `series_scale`) that are added
  when the rows are stacked rather than by feature generation.

  **The family cell says which models asked for it.** A user who picked
  Naive, ARIMA and XGBoost for one series saw a bare `tree` and reasonably
  asked why. It is a consequence, not a setting: Naive and ARIMA take no
  features, XGBoost is in the tree family, so the tree branch is what gets
  built. The cell now names the selected models that put the series in
  that family.

  **MAPE%, sMAPE% and BIAS% on the pooled rows.** The payload carried them
  all along — `_fold_metrics_json` has had them since the drill-down was
  written. The pooled model table and its fold table just never rendered
  the columns the local fit table has, so the pooled model looked like it
  was scored on less.

  **Unticking a pooled booster now drops its panel search.** The column at
  28–30 was labelled TUNE and did not tune: it toggles
  `pooledConfig.estimators`, which is what RUN means at 19–21. Meanwhile
  the panel-search card read the per-series tune plan, where
  `Global pooled::<variant>` sits, and nothing joined the two — so
  unticking took the booster out of the run while "Panel searches · 1"
  went on offering a search for it, and the run would have performed it.
  The column is named RUN, unticking strips the key from every series'
  plan, the card filters against the live pool, and `_run_panel_tuning`
  refuses a booster that is not in it. Re-ticking RUN deliberately does
  not bring the search back: a search is chosen by the TUNE column inside
  the dialog, and resurrecting one the user cannot see would be worse.

  **The panel search has its own budget.** It was sharing the per-series
  method and cap, and the unit of work is not the same: a per-series trial
  fits one model over one series' rolling origins, while a panel trial
  fits one model over EVERY covered series at every origin. A 10-minute
  cap that a per-series search never reaches stopped a thirty-trial panel
  search after two, reported as "2 trials" with nothing saying the budget
  rather than the space had run out. There is a PANEL SEARCH card beside
  the panel plan with its own method and cap (default 30 minutes), the row
  now reads "2 of 30 trials · timeout after 600s", and the budget travels
  as a dict so that an explicit "no limit" stays different from "not
  given" — the first version collapsed the two and turned one into the
  other.

- **[2026-10-07 change] The pooled model's series are its own.** Reported
  as four things with one principle behind them: *treat series separately,
  and pooled with its own series separately; only the head-to-head table
  compares.* Everything after 31–33 was still reading the pooled model's
  coverage off the per-series tables.

  **The gate said "covers 1 series" about a model searched on five.**
  `_panel_gate` aggregated the pooled rows out of `tune_results`, which
  holds one table per series CARRIED into 31–33 — so a pooled model
  scored on the whole pool reported whatever subset happened to have been
  carried. Its coverage now comes from the panel search's own `covered`
  when there was a search, and from the pool when there was not.

  **The refit then covered one series too.** `_run_panel_refit` added the
  pooled configuration to the ticked series only. The two ticks are
  independent decisions — a series is ticked for its own models, a pooled
  model for the whole pool it was fitted on — so the plan is now built by
  `_panel_refit_work`, which walks the pooled model's own coverage and
  unions it with the ticked series. The forward button names both counts.

  **Two sources disagreed about one number.** Each series' gate table
  carries a `Global pooled::<variant>` row written before the panel
  search, scoring a different configuration from the one the search
  settles on. The screen showed the search's number and `_resolve_picks`
  read the table's, so a series listed as deployable at 32–33 was silently
  dropped at 34 — two of four covered series got a pooled refit and
  nothing said why. When a panel search exists it is now the authority on
  the pooled configuration and on its per-series eligibility.

  Step 32's floor still applies per series inside the pool: a pooled model
  the median series is better off with can still lose to one particular
  series' own benchmark, and it gets no bundle for that series. The row
  says `N series / M clear their own floor` rather than leaving the
  difference to be discovered at step 34, and a series that could not be
  refit at all is named in a banner instead of just missing.

  **Step 35 had nowhere to show a pooled bundle.** The page lists the
  ticked series and the pooled zips sat inside them, so a pooled model
  ticked for export appeared nowhere. It has its own table now, with one
  row per model and its zip for every series it was refit on — assembled
  per series because the forecast a bundle ships is that series'
  forecast, and a bundle with no forecast is not deployable.

  **22–27's pooled `open` is the same report a series gets.** It was a
  chip list beside a dialog with stat cards, strategy and holiday
  controls and every candidate grouped and marked. `featuresBody` is
  lifted out of `renderScreen15` and both now use it — it is the same
  build, so two renderers would have been two descriptions of one thing
  drifting apart. The panel's report is produced by running phase F on the
  selection series with the tree family, which is the same slice and the
  same columns the pooled path uses; `columns_match` says so for the file
  in front of you rather than asking for trust. The controls are dropped
  in that dialog because they act on the open series, and the panel's
  feature set has none.

  Found on the way: `closeSeriesModal` cleared a hand-written list of
  dialog keys and the Esc handler guarded on a second copy of it. The
  pooled feature dialog was in neither, so Close, Esc and a click on the
  backdrop all did nothing and the scrim then swallowed every later click
  on the page. There is one list now, and Esc asks the DOM whether a
  dialog is open rather than a list that goes stale.

  One more the screenshot caught after the walk was green: every zip a
  pooled model produced came out with the same filename, so downloading
  its three series collided in the browser's folder and two were silently
  renamed. A bundle built for a named series carries that series in its
  filename; the single-series path is unchanged.

- **[2026-10-09 change] The pooled model is configured, searched, shown
  and shipped on its own.** Five reports, all of them the same mistake in
  a different place: the pooled model borrowing a series' state because
  it was stored where a series' state is stored.

  **Its feature settings are its own.** Both read one file-wide
  `features_config`, so changing a holiday country, a feature budget, the
  forecast strategy or a known-ahead answer on ONE series' features
  screen rebuilt the pooled model — one model across the whole panel,
  silently re-specified from a screen about one of its members.
  `_pooled_features_config` is a second object, seeded from the file-wide
  config the first time it is asked for (which is when 22–27 first draws
  its table, so a country set before the pool was formed still carries
  over) and independent after that. `_apply_features_config` is lifted
  out of the endpoint so the same validator polices both, and
  `/api/files/<id>/pooled/features-config` patches the pooled copy alone.
  `_run_phase_f` takes a `cfg_override`, the pooled report passes it, and
  every fit context now carries `pooled_cfg` and
  `pooled_known_ahead_cols` so the GLOBAL branch of the fitter reads the
  pooled answers rather than whichever series it happens to be forecasting.

  The pooled dialog's controls had to move with it. EVALUATION,
  STRATEGY, HOLIDAYS, the known-ahead toggles and the `edit config` form
  were all still rendered inside it, showing the POOLED values and
  writing the SERIES config — the exact leak the split was made to close,
  in the one dialog where it would be least expected. Making them inert
  would have closed it too, but it would also have taken away the only
  way to configure the pooled model at all: the accidental one, through a
  series' screen before the pool formed. So `featuresBody` routes every
  control through `act()`, which prefixes the action with `pooled-` for
  that dialog, and six handlers patch the pooled config through its own
  endpoint. The two screens are now the same screen differing in one
  thing: which object a click lands on. The family pills stay inert there
  (the pooled estimator is a booster; there is no linear branch to pick)
  and the shared `edit config` form is replaced by a feature-budget box
  of its own, because that form reads the open series' report.

  **The panel search tick belonged to no series.** It lived inside a
  series' tune list as `Global pooled::<variant>`, so unticking that
  series' own models took the panel search away with it, and the search
  card appeared only while some series was also being tuned. One panel
  search is one search across the whole pool, so `state.pooledTune` is
  its own list, driven by a TUNE column on the pooled results row, and
  `panel_tune` is sent explicitly rather than inferred from the per-series
  plan. A run with no per-series plan but a booster in the pool is now a
  legitimate run.

  **No pooled rows inside a series' own tables.** `Global pooled` was a
  row in each series' fit table, its gate table and its counts, with its
  own ticks there as well — the same model in two places with two sets of
  controls, inviting the comparison the two tables are kept apart to
  avoid. `localRows` filters it out of every per-series table on a panel
  file; the head-to-head column (*vs local winner*) is where the
  comparison belongs, and a single-series file has no pool to filter.

  **Base or tuned is the user's choice.** The gate picks which
  configuration ships by default; a search that lost by less than the
  margin is still a configuration someone may have reasons to prefer. The
  Ships cell is two pills, `_resolve_picks` offers the tuned row whenever
  the search produced parameters (not only when it promoted them), and
  `_panel_refit_work` accepts `{variant, config}`. The per-series hard
  floor is the one rule the choice does not override: a pooled model that
  loses to a series' own benchmark gets no bundle for that series,
  whichever configuration was chosen.

  Found while wiring that up: `start_panel_refit` did
  `[str(k) for k in body["pooled"]]`, which turned `{variant, config}`
  into a Python repr that matched no row — so choosing *tuned* refit
  nothing and reported nothing wrong. It passes the ticks through
  unmangled, and a test holds the endpoint to it.

  **One download and a save for the pooled model.** Step 35 offered a
  download per series and no save at all. One estimator is one thing to
  fetch, so `/bundles/pooled/download` returns the set as a single file
  the way "download all" does for a series. They cannot be merged into
  one runnable bundle — `inference.py` forecasts one series against one
  schema — and the note on the screen says so rather than leaving the
  reader to wonder. `open` still lists them one by one, and each row now
  has a name box: `savePooledModel` names the series from the row rather
  than from whatever Phase G has open, because the series a pooled bundle
  belongs to is not the series on screen.

  **SKILL blank at the gate — not reproduced.** Two faithful panel runs,
  with and without tuning and with the pooled row carried into 31–33,
  both returned populated skill (0.38 and 0.34). Rather than guess, the
  two ways a blank can arise are now closed off: `_run_tuning_and_gate`
  backfills `skill` from the row's own MSE and the benchmark's whenever
  `_score_on_test` returned None for it, and the cell prints
  **no benchmark** instead of an em dash — so a blank there now means one
  thing only, and says it.
