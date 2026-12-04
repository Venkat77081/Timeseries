# Plan — optional forecasting layers (modules)

Written 2026-12-04 against branch `claude/laughing-rubin-u4cq0d`. Six layers,
each a **module the user switches on or off per run**. With every module
off, the tool behaves exactly as it does today.

| # | Module | User-facing name | Plugs in at | Depends on | Effort |
|---|---|---|---|---|---|
| L1 | Residual hybrid | "Trend + tree on residuals" | steps 28–29, 34–35 | — | M |
| L5 | Calibrated intervals | "Calibrated P10/P50/P90" | after step 30; 34–35 | — | S–M |
| L2 | Constrained ensemble | "Combine models" | new step 30.5 | P0.1 | M |
| L3 | Online weighting | "Keep re-weighting after deploy" | Predict / step 37 | L2, P0.4 | M |
| L4 | Hierarchical reconciliation | "Make levels add up" | step 5 + after 30 / 34 | hierarchy declared | L |
| L6 | Decision optimisation | "Turn forecasts into orders/plans" | new stage after Predict | L5 | L |

S ≈ 2–3 days, M ≈ 4–6 days, L ≈ 8–12 days, each including tests and the
bundle (`inference.py`) side. Order below is the recommended build order.

---

## 0. Shared groundwork (build once, every module uses it)

### P0.1 Keep the validation forecasts, not just their scores
`_run_base_validation` (app.py) already produces, per model per fold, the
forecast at every rolling origin (`positions, mean, lo, hi` from
`_rolling_origin_forecast`) — then keeps only the metrics. Store them:

```
fit_results[series]["oof"] = {
  "<model>::<variant>": {"fold": [...], "origin": [...], "horizon": [...],
                         "y_true": [...], "y_pred": [...]}
}
```

L2 (weights), L3 (initial weights), L4 (error covariance) and L5 (error
quantiles) are all computed from this. Nothing else needs refitting.
Size is small (eval points × models), and it is already scoped by the
stale-result fingerprint added on this branch, so it can never describe an
old split.

### P0.2 One switchboard: `layers_config`
Same pattern as `features_config` (`DEFAULT_FEATURES_CONFIG` in app.py):

```python
DEFAULT_LAYERS_CONFIG = {
  "hybrid":      {"enabled": False, "trend": "ridge_fourier"},
  "intervals":   {"enabled": False, "quantiles": [0.1, 0.5, 0.9], "method": "conformal"},
  "ensemble":    {"enabled": False, "loss": "mae", "max_weight": 0.6, "members": "auto"},
  "online":      {"enabled": False, "rule": "hedge", "eta": 0.5, "floor": 0.05},
  "hierarchy":   {"enabled": False, "levels": [], "method": "mint_shrink"},
  "decision":    {"enabled": False, "problem": "newsvendor", "costs": {}, "constraints": {}},
}
```

- `GET/POST /api/files/<id>/layers` — read/save, with the dependency rules
  enforced server-side (L3 needs L2, L6 needs L5, L4 needs a hierarchy).
- Added to `_upstream_fingerprint`, so switching a module on/off after
  fitting clears stale Phase G results, exactly like changing the split.
- Recorded in every bundle's `meta.json`, so a deployed model says which
  layers produced it.

### P0.3 One screen: "Optimisation layers"
**Built (M0):** placed at **step 18.5**, between Phase E and step 19 — not
27.5 as first sketched — because L1 adds hybrid rows to step 20's table,
so the layers must be known before that table is built. One card
per module: what it does in one line, a toggle, its few settings, and —
when it cannot be used — why (greyed, with the reason, never hidden;
same convention as step 33's disabled-with-reason rows). L4/L6 cards ask
for their extra inputs (hierarchy columns; costs/constraints).

### P0.4 Post-deployment store (shared with roadmap step 37)
`ROADMAP-36-38.md` §0 already designs it: `model_store/<id>/forecasts.jsonl`,
`actuals.jsonl`, `monitor.json`. L3 adds `weights.jsonl` beside them. Build
the store once for both.

### P0.5 The rule every module obeys

**With no layer switched on**, steps 28–35 run exactly as they do today
(the only change is the leak fix in L1, decision 1). **With layers on**,
the normal rows are always still there: step 30 and the 32–33 table list
standard and layer rows side by side, with a "Source" column (Standard /
L1 hybrid / L2 ensemble …), a filter (All · Standard only · With layers)
and a summary line "best without layers vs. best with layers". The user
ticks what to refit and export, from either group or both.

**A module adds a candidate; it never silently replaces one.** Its output
is a new row (e.g. `Ensemble`, `XGBoost · hybrid`) that goes through the
same step 32 promotion gate and the hard floor against seasonal naive. If
it does not beat the base models on the held-out window, the user sees it
lose, with the numbers. Intervals (L5) and reconciliation (L4) are applied
*to* rows and shown side by side with the uncalibrated / unreconciled
version, so their effect is visible rather than assumed.

---

## L1 — Residual hybrid (build first: it also fixes a leak)

**Why first.** Today's "detrended" tree variant does not detrend: the
target stays raw and `residual_from_trend` (= y_t − trend_t, unshifted)
is fed as an input at the row being predicted. Measured: with detrending
on, scrambling the future actuals moves the forecast by up to 5.5; with it
off, by 0.00. So validation/test scores for detrended tree rows are partly
reading the answer, and the forecast still plateaus on a rising trend.

**Mechanism.** Per fold, on that fold's train rows only:
1. Fit the trend model: Ridge on `t` (option: `t` + Fourier terms of
   period m, or a piecewise-linear `t` with a few knots).
2. Residual target `r = y − trend(t)`.
3. Tree model trained on `r` with the usual Phase F features (lags of `r`,
   calendar, exog). **Remove** the `residual_from_trend` input feature.
4. Forecast `ŷ = trend(t_future) + tree(features)`.

**Code.**
- `ingest/modeling.py`: `fit_forecast_ml_direct/recursive` gain a
  `hybrid` path; `FoldTransformers.detrend` becomes the stored trend model
  (coefficients, not just intercept/slope); `fitted["kind"] = "ml_hybrid"`.
- `ingest/eligibility.py`: variant renamed `hybrid`; description already
  promises this behaviour, so it becomes true.
- `ingest/refit.py`, `ingest/bundle.py`, `bundle_template/inference.py`:
  replay the trend model on new dates, add it back.
- Without the module switched on, the current "detrended" variant is
  removed (it leaks) and trees run as "standard".

**Tests.** Leak test (scrambled future ⇒ identical forecast) for every
ML kind; extrapolation test (pure linear trend + noise: hybrid within 5 %
of truth 30 steps out, plain tree plateaus); bundle round-trip.

**Done when.** No future value can change any forecast (asserted for all
model kinds), and a hybrid row appears in steps 29–35 and in bundles.

---

## L5 — Calibrated intervals (P10/P50/P90)

**Mechanism.** Split-conformal per horizon from P0.1's stored errors:
for horizon k, take the empirical quantiles of `y_true − y_pred` across
all validation origins at that horizon; band = point + quantile. P50 can
be the point forecast or point + median error (bias-corrected, option).
Later option: conformalised quantile regression (CQR) for ML models using
LightGBM/CatBoost quantile objectives.

**Where.** Computed after step 30 for every row; step 30 already reports
coverage, which becomes the check ("P10–P90 covered 79 % of validation
points, target 80 %"). Step 32 re-scores coverage on the test window.
Refit (34) carries the per-horizon offsets; the bundle ships them, so
`inference.py` outputs `p10, p50, p90` columns.

**Code.** New `ingest/intervals.py` (pure functions + tests); hook in
`_run_base_validation` after metrics; `metrics.py` gains pinball loss and
interval coverage per quantile; frontend adds a band chart and the
coverage line.

**Done when.** On a synthetic series with known noise, empirical coverage
of P10–P90 on the test window is 80 % ± 5 % across seeds.

---

## L2 — Constrained ensemble ("Combine models")

**Mechanism.** From P0.1, build the matrix of validation forecasts
(points × models). Solve

  min_w  loss(y, F·w)   s.t.  w ≥ 0,  Σw = 1,  w ≤ max_weight

with `scipy.optimize.minimize(method="SLSQP")` (scipy is already present
via statsmodels). Loss options: MAE, RMSE, pinball (P50).

**Avoiding self-grading.** Weights are fitted on folds 1..k−1 and scored
on fold k (and then the test window at step 32). The final weights for
deployment are refitted on all folds.

**Members.** Default "auto": the eligible models that beat seasonal naive
on validation, deduplicated by family if two are near-identical
(correlation of errors > 0.98), capped at 6. User can tick members
manually on the 30.5 screen.

**Where.** New step 30.5 "Combine models": shows the weights (bar), the
ensemble's validation score next to the best single model, and members
dropped with reason. The `Ensemble` row then goes through 31 (tuning is
skipped for it — members keep their own tuning), 32 (gate), 33–35. Refit
refits each member on full history; the bundle contains every member's
fitted object plus `weights.json`; `fitted["kind"] = "ensemble"`.

**Code.** New `ingest/ensemble.py` (solver, member selection, tests);
`_run_base_validation` appends the ensemble row; `refit.py`/`bundle.py`
recurse over members; `inference.py` sums weighted member forecasts (and
weighted L5 bands if both modules are on — or recalibrates the ensemble's
own residuals, which is more correct; plan for the latter).

**Done when.** Weights satisfy constraints exactly (tested), ensemble
never scores worse on validation than the best member by construction of
the out-of-fold check being reported honestly, and the bundle reproduces
the reference forecast.

---

## L3 — Online weighting ("Keep re-weighting after deploy")

**Mechanism.** After each batch of new actuals for a deployed ensemble:

  w_i ← w_i · exp(−η · loss_i) , then floor at `floor`, renormalise.

Options: Hedge (above), exponentially-decayed inverse error, or "fixed"
(off). `floor` (default 5 %) lets a model recover after a regime shift.

**Where.** Predict screens / step 37. Needs P0.4: the forecasts that
were issued and the actuals that later arrived. On each new actuals
upload: score each member's issued forecast, update weights, append a
line to `weights.jsonl`, show a weights-over-time chart. Weights are
versioned; the bundle reads the latest `weights.json` (the
`inference.py` API takes an optional weights file).

**Guardrails.** Max change per update (e.g. ±0.15) so one bad week cannot
swing everything; alert when one model hits the floor for N updates
("consider retraining", feeding roadmap step 38).

**Done when.** Simulated regime switch (model A good then bad): A's
weight falls below B's within the expected number of updates, and a
replay of `weights.jsonl` reproduces the current weights.

---

## L4 — Hierarchical reconciliation

**Precondition.** The user declares levels at step 5 (column roles), e.g.
`sku → category → total` using existing group-key columns. Without that
the card is disabled with the reason.

**Mechanism.** Build aggregated series by summing the bottom level (a
new cleaning-time product, same steps 6–18 applied per level). Forecast
every level with the normal pipeline. Reconcile with MinT (shrinkage
covariance of P0.1's validation errors); fallback OLS / WLS-structural
when there are too few errors for a stable covariance. Option to use
Nixtla `hierarchicalforecast` instead of an in-house ~150-line MinT.

**Where.** Shown after step 30 (reconciled vs. base scores per level) and
applied again at step 34. The bundle becomes a *bundle of bundles* with
`S` (summing matrix) and `G` (reconciliation matrix).

**Effort note.** Largest module: per-level series multiply fitting time
(do it after the performance work — parallel series fitting).

**Done when.** Reconciled forecasts sum exactly at every level (tested),
and reconciliation is reported per level, including where it hurt.

---

## L6 — Decision optimisation ("Turn forecasts into orders/plans")

**Precondition.** L5 (needs quantiles / scenarios, not a point).

**Stage 1 — newsvendor (small).** Per series: order quantity = forecast
quantile at the critical ratio `Cu / (Cu + Co)`, from the user's
underage (stockout) and overage (holding) costs. Optional lead time
(sum the forecast over the lead-time window), MOQ and pack size
(round up).

**Stage 2 — constrained plan (large).** Multi-series, multi-period
MILP: shared capacity, budgets, MOQs, lead times, service-level targets.
`scipy.optimize.milp` for small problems; OR-Tools CP-SAT/PuLP when
integer constraints grow. Inputs: a costs/constraints form plus an
upload template (CSV per series).

**Where.** New stage after Predict ("Plan"), using the deployed
bundle's quantile output. Outputs a downloadable plan with the cost
breakdown and which constraints were binding.

**Done when.** Newsvendor matches the analytic optimum on test cases;
MILP plans satisfy every constraint (asserted) and report expected cost.

---

## Milestones

| Milestone | Contents | Gives the user |
|---|---|---|
| **M0** ✅ | P0.1, P0.2, P0.3 (switchboard + screen + stored validation forecasts) | the Layers screen, all cards greyed "coming next" except finished ones |
| **M1** ✅ | L1 hybrid + leak fix | trustworthy ML scores; hybrid trees |
| **M2** ✅ | L5 intervals | P10/P50/P90 in every bundle |
| **M3** ✅ | L2 ensemble | an `Ensemble` candidate competing in 30–35 |
| **M4** ✅ | P0.4 + L3 | re-weighting after deployment (shares work with roadmap step 37) |
| **M5** ✅ | L6 stage 1 | order quantities from costs |
| **M6** ✅ | L4 hierarchy | coherent multi-level forecasts |
| **M7** ✅ | L6 stage 2 | constrained plans |

Before M6, do the performance items already identified (parallel series
fitting, shortlist-first screening), because hierarchies multiply the
number of series fitted.

## Decisions needed from you

1. ~~**Leak fix scope (M1):** remove today's leaking "detrended" variant
   even for users who do not switch L1 on?~~ **Decided: yes, removed for
   everyone.** A strong trend now marks tree models "degraded" instead.
2. ~~**Ensemble members (M3):** automatic by default, or always ask?~~
   **Decided 2026-12-04:** automatic by default (eligible → beats seasonal
   naive → de-duplicated → top 6 → weights may still be 0), with a manual
   override: a tick box per model on the 30.5 screen, saved per series.
3. ~~**Online updates (M4):** automatic on every actuals upload, or
   proposed and confirmed by a person?~~ **Built with both**, chosen per saved
   model on the Forecast screen; "propose, I confirm" is the default.
4. **Hierarchy (M6):** which levels does your data really have (e.g.
   SKU → category → store → region)?
5. **Decision layer (M5/M7):** what decision — reorder quantities,
   staffing, something else — and which costs/constraints matter?
