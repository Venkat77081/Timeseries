// Phase A — ingest wizard (design option 1a: linear wizard, one decision
// per screen, detection pre-filled). Talks to the real Flask backend in
// backend/app.py, which implements the pipeline from chats/chat1.md.
"use strict";

const screenEl = document.getElementById("screen");
const stepsEl = document.getElementById("steps");
const railEl = document.getElementById("rail");

// The pipeline, as one table. The rail, the "Phase X · Step n" eyebrow and
// the reachability of a step all read from here, so there is exactly one
// place that knows what the pipeline is -- previously the phase was hand
// written into each screen's markup and the step number lived in a
// free-text note, which is why several screens disagreed about which step
// they were showing.
const PIPELINE = [
  { phase: "A · Ingest", steps: [
    { n: 1,  label: "Upload file",            screen: 1 },
    // Numbered as the backend modules are: parse.py is steps 2-3
    // (encoding/delimiter, header row), gate.py step 4, roles.py step 5.
    // The rail used to call the gate 3 and roles 4, leaving step 5 missing
    // between "4 · Column roles" and "6 · Dtypes".
    { n: "2–3", label: "Parse settings",      screen: 2 },
    { n: 4,  label: "Size & emptiness gate",  screen: 3 },
    { n: 5,  label: "Column roles",           screen: 4 },
  ]},
  { phase: "B · Clean", steps: [
    { n: 6,  label: "Dtypes",                 screen: 5 },
    { n: 7,  label: "Duplicate timestamps",   screen: 28 },
    { n: 8,  label: "Sort, index, frequency", screen: 29 },
    { n: 9,  label: "Incomplete final period", screen: 30 },
  ]},
  { phase: "C · Profile", steps: [
    { n: 10, label: "Column report",          screen: 7 },
    { n: 11, label: "Missingness",            screen: 8 },
  ]},
  { phase: "D · Split", steps: [
    { n: 12, label: "Chronological split",    screen: 10 },
  ]},
  { phase: "E · Prepare", steps: [
    { n: 13, label: "Gap provenance",         screen: 11 },
    { n: 14, label: "Intermittency",          screen: 23 },
    { n: 15, label: "Missing observations",   screen: 24 },
    { n: 16, label: "Outliers",               screen: 25 },
    { n: 17, label: "Variance",               screen: 26 },
    { n: 18, label: "Seasonality",            screen: 27 },
  ]},
  // Optimisation layers are chosen here, BEFORE step 20: layer L1 adds
  // hybrid rows to step 20's table, so it has to be known when that table
  // is built. Later layers (L2, L5 ...) plug in at 30+ but are switched on
  // here too, so there is one place that says how this run is set up.
  { phase: "Optimisation", steps: [
    { n: "18.5", label: "Layers",             screen: 31 },
  ]},
  { phase: "E2 · Eligibility", steps: [
    { n: 19, label: "Decision profile",       screen: 13 },
    { n: 20, label: "Thresholds & gate",      screen: 13 },
    { n: 21, label: "Branch select",          screen: 13 },
  ]},
  { phase: "F · Features", steps: [
    // Matches features.py: 22 sets up the fold transformer, 23 generates,
    // 24 profiles, 25 cleans (25.5 ratio re-check), 26 prunes (26.2 VIF)
    // and selects, 27 reports the final fold matrices.
    { n: 22, label: "Fold transformer setup", screen: 15 },
    { n: 23, label: "Candidate generation",   screen: 15 },
    { n: 24, label: "Feature profiling",      screen: 15 },
    { n: 25, label: "Cleaning",               screen: 15 },
    { n: 26, label: "Pruning, VIF & selection", screen: 15 },
    { n: 27, label: "Final fold features",    screen: 15 },
  ]},
  { phase: "G · Model", steps: [
    { n: 28, label: "Shortlist",              screen: 16 },
    { n: 29, label: "Fit in every fold",      screen: 16 },
    { n: 30, label: "Base validation",        screen: 16 },
    // Layer L2's panel sits on the same screen, under the step 30 table.
    { n: "30.5", label: "Combine models",     screen: 16 },
    { n: 31, label: "Hyperparameter tuning",  screen: 17 },
    // 32 and 33 are one screen and have been since they were merged:
    // the gate's verdict and the decision it drives are the same table.
    // Two rail entries pointing at it read as two steps that do not
    // exist.
    { n: "32–33", label: "Test window & select models", screen: 18 },
    { n: 34, label: "Refit on full history",  screen: 20 },
    { n: 35, label: "Deployable bundles",     screen: 21 },
  ]},
];

// Step 6 keeps screen 5 so the route into Phase B is unchanged; the other
// three take fresh numbers.
const CLEAN_SCREEN = { 6: 5, 7: 28, 8: 29, 9: 30 };
const CLEAN_TITLES = { 6: "Dtypes", 7: "Duplicate timestamps", 8: "Sort, index, frequency", 9: "Incomplete final period" };

const ALL_STEPS = PIPELINE.flatMap((p) => p.steps.map((s) => ({ ...s, phase: p.phase })));

/** The step a given screen is showing (the first one mapped to it). */
function stepForScreen(screen) {
  return ALL_STEPS.find((s) => s.screen === screen) || null;
}

/**
 * How far along the pipeline a screen sits.
 *
 * Deliberately NOT the screen number. Splitting Phase E gave its steps
 * screens 22-27, which are numerically past Phase G's 16-21 -- so a
 * `maxScreen` comparison would have unlocked the whole of model fitting
 * the moment someone opened gap provenance. Position in PIPELINE is the
 * only ordering that means anything.
 */
function pipelinePos(screen) {
  const i = ALL_STEPS.findIndex((s) => s.screen === screen);
  return i === -1 ? -1 : i;
}

// The seven phases the top bar's stepper shows. Each groups PIPELINE
// phases (by their key letter) or Predict screens; the sub-tab row under
// the stepper lists the current phase's screens. One screen can carry
// several steps (step 19-21 is one table), so tabs are per screen.
const PHASES = [
  { label: "Ingest",  groups: ["A · Ingest"] },
  { label: "Clean",   groups: ["B · Clean"] },
  { label: "Profile", groups: ["C · Profile"] },
  { label: "Prepare", groups: ["D · Split", "E · Prepare", "Optimisation"] },
  { label: "Models",  groups: ["E2 · Eligibility", "F · Features", "G · Model"], until: 18 },
  { label: "Deploy",  groups: ["G · Model"], from: 20, predict: [40, 41, 42] },
  { label: "Plan",    predict: [43, 44] },
];
// Short names for screens that hold several steps, so a tab reads as a place.
const TAB_LABELS = { 13: "Eligibility", 15: "Features", 16: "Fit & validate", 17: "Tuning", 18: "Test & select" };

function phaseTabs(ph) {
  const tabs = [];
  const seen = new Set();
  for (const st of ALL_STEPS) {
    if (!(ph.groups || []).includes(st.phase)) continue;
    const pos = pipelinePos(st.screen);
    if (ph.until != null && pos > pipelinePos(ph.until)) continue;
    if (ph.from != null && pos < pipelinePos(ph.from)) continue;
    if (seen.has(st.screen)) { tabs.find((t) => t.screen === st.screen).nLast = st.n; continue; }
    seen.add(st.screen);
    tabs.push({ screen: st.screen, n: st.n, nLast: st.n, label: TAB_LABELS[st.screen] || st.label, predict: false });
  }
  for (const sc of ph.predict || []) {
    const st = PREDICT_STEPS.find((x) => x.screen === sc);
    if (st) tabs.push({ screen: sc, n: null, label: st.label, predict: true });
  }
  return tabs;
}

function phaseOfScreen(screen) {
  return PHASES.findIndex((ph) => phaseTabs(ph).some((t) => t.screen === screen));
}

function renderRail() {
  const cur = state.screen;
  const curPos = pipelinePos(cur);
  const reachedPos = Math.max(state.maxPos || 0, curPos);
  const curPhase = phaseOfScreen(cur);
  const reachable = (t) => (t.predict ? predictReach(t.screen) : pipelinePos(t.screen) <= reachedPos);
  const phaseBtns = PHASES.map((ph, i) => {
    const tabs = phaseTabs(ph);
    const target = tabs.find(reachable);
    const isPredict = tabs.every((t) => t.predict);
    const current = i === curPhase;
    // Training phases are done once the run is past them; the predict-side
    // phases are never "done", they are places you go back to.
    const done = !current && curPhase !== -1 && !isPredict && i < curPhase && curPos !== -1;
    const action = target && target.predict ? "predict-goto" : "goto-screen";
    return `<button class="phase${current ? " current" : ""}${done ? " done" : ""}"
                    data-action="${action}" data-screen="${target ? target.screen : ""}"
                    ${target ? "" : "disabled"} ${current ? 'aria-current="step"' : ""}>
              <span class="phase-dot">${done ? "✓" : i + 1}</span><span>${esc(ph.label)}</span>
            </button>`;
  }).join("");
  const tabs = curPhase === -1 ? [] : phaseTabs(PHASES[curPhase]);
  const tabRow = tabs.length ? `<div class="subtabs" role="navigation" aria-label="Steps in this phase">
      ${tabs.map((t) => {
        const on = t.screen === cur;
        const num = t.n == null ? "" : `<span class="n">${t.n === t.nLast ? t.n : `${String(t.n).split("–")[0]}–${String(t.nLast).split("–").pop()}`}</span>`;
        return `<button class="subtab${on ? " current" : ""}" data-action="${t.predict ? "predict-goto" : "goto-screen"}"
                        data-screen="${t.screen}" ${reachable(t) ? "" : "disabled"} ${on ? 'aria-current="page"' : ""}>
                  ${num}<span>${esc(t.label)}</span></button>`;
      }).join("")}
    </div>` : "";
  railEl.innerHTML = `
    <div class="appbar-row">
      <button class="rail-brand" data-action="go-home" title="Back to the start">
        <svg class="brand-mark" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="7"/><path d="M6 17 L11 11 L15 14 L20 8"/></svg>
        <span>Forecast Studio</span>
      </button>
      ${state.filename ? `<span class="run-chip" title="${esc(state.filename)}">${esc(state.filename)}</span>` : ""}
      <nav class="phases" aria-label="Phases">${phaseBtns}</nav>
      <div class="appbar-end">${themeToggle()}</div>
    </div>
    ${tabRow}
  `;
  railEl.querySelectorAll("[data-action]").forEach((el) =>
    el.addEventListener("click", () => handleAction(el.dataset.action, el)));
}

const ROLE_OPTIONS = [
  { value: "date", label: "Date" },
  { value: "target", label: "Target" },
  { value: "group", label: "Group key" },
  { value: "regressor", label: "Regressor" },
  { value: "ignore", label: "Ignore" },
];

const FORMAT_OPTIONS = [
  { value: "delimited", label: "Delimited text (csv/tsv)" },
  { value: "xlsx", label: "Excel (.xlsx)" },
  { value: "xls", label: "Excel 97-2003 (.xls)" },
  { value: "json", label: "JSON" },
  { value: "parquet", label: "Parquet" },
];

const ENCODING_OPTIONS = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16", "ascii"];
const DELIMITER_OPTIONS = [
  { value: ",", label: "comma ," },
  { value: ";", label: "semicolon ;" },
  { value: "\t", label: "tab \\t" },
  { value: "|", label: "pipe |" },
];

// Phase B — every confirmed column defaults to the kind implied by its role,
// but can be overridden to any of these regardless of role (see ingest/clean.py).
const KIND_OPTIONS_FALLBACK = ["date", "numeric", "boolean", "category", "text", "drop"];
const KIND_LABELS = { date: "Date", numeric: "Numeric", boolean: "Boolean", category: "Category", text: "Text", drop: "Drop" };
const DEFAULT_KIND_BY_ROLE = { date: "date", target: "numeric", regressor: "numeric", group: "category" };

// Phase C — step 11 missingness decisions (recorded for Phase D, not applied now).
const PROFILE_DECISION_LABELS = {
  mark_outage: "Mark as outage — exclude from training",
  start_after_gap: "Start series after the gap",
  treat_as_missing: "Treat as missing anyway",
  drop: "Drop column",
  keep: "Keep and decide later",
};
const PROFILE_KIND_BADGE = { numeric: "NUM", categorical: "CAT", boolean: "BOOL", datetime: "INDEX" };

/* ------------------------------------------------------------- theming ---
 * Two themes, one switch, remembered per browser. The default is light,
 * deliberately: the tool is read in daylight next to spreadsheets more
 * often than not, and a page that changes appearance because of an OS
 * setting the reader may not know about is a page they cannot describe to
 * a colleague. The choice is explicit and it sticks.
 */
const THEME_KEY = "forecast-studio-theme";

function storedTheme() {
  try {
    const v = localStorage.getItem(THEME_KEY);
    return v === "dark" || v === "light" ? v : null;
  } catch (err) {
    return null;  // private mode, blocked storage: fall back to the default
  }
}

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  try {
    localStorage.setItem(THEME_KEY, state.theme);
  } catch (err) {
    /* remembering it is a convenience; not remembering it is not a failure */
  }
}

const ICON_SUN = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <circle cx="12" cy="12" r="4.2" stroke="currentColor" stroke-width="2"/>
  <path d="M12 2.6v2.2M12 19.2v2.2M21.4 12h-2.2M4.8 12H2.6M18.6 5.4l-1.6 1.6M7 17l-1.6 1.6M18.6 18.6 17 17M7 7 5.4 5.4"
        stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
</svg>`;
const ICON_MOON = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M20 14.2A8.4 8.4 0 0 1 9.8 4a8.4 8.4 0 1 0 10.2 10.2Z"
        stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>
</svg>`;

/** The control says what pressing it will do, not what is on now. */
function themeToggle(extraClass = "") {
  const toDark = state.theme !== "dark";
  return `<button class="theme-toggle ${extraClass}" data-action="toggle-theme"
                  title="Switch to ${toDark ? "dark" : "light"} mode"
                  aria-label="Switch to ${toDark ? "dark" : "light"} mode">
    ${toDark ? ICON_MOON : ICON_SUN}<span>${toDark ? "Dark" : "Light"}</span>
  </button>`;
}

const state = {
  theme: "light",
  predictHistoryPoints: 8,   // periods of history drawn before the origin (5-20)
  predictRollup: null,       // cadence the forecast is READ at; null = the model's own
  predictHint: "",           // why a refusal happened, when the bundle's own message names a symptom
  // 0 is the landing screen: train or predict. The wizard still starts at
  // 1, and every existing route into it is unchanged.
  screen: 0,
  fileId: null,
  filename: null,
  sizeLabel: null,
  format: null,
  settings: { format: null, encoding: null, delimiter: null, header_row: 0, sheet_name: null },
  rawPreview: [],
  sheetNames: [],
  sheetRowCounts: {},
  encodingGuess: null,
  delimiterGuess: null,
  headerGuess: null,
  parsed: null,
  parseError: null,
  seasonalPeriod: 12,
  frequency: null, // { has_time, label, suggested_seasonal_period } — detected cadence of the date column
  gate: null,
  roles: null,
  columnRoles: {}, // { columnName: 'date'|'target'|'group'|'regressor'|'ignore' }
  seriesStats: null,
  confirmed: null,
  // Phase B — structural cleaning (steps 6-9)
  cleaningReport: null, // last /clean/preview response
  cleanDecisions: { dtype_decisions: {}, agg_overrides: {}, freq_override: null, truncate: true },
  cleanApplied: null, // last /clean/apply response
  // Phase C — profiling & missingness (steps 10-11)
  profileColumns: null, // array from GET /profile/columns
  profileTarget: null, // object from GET /profile/target
  profileSeriesKey: null, // currently selected series for the target-over-time plot
  profileColumnsScope: null, // which series (or ALL_SERIES) the column cards describe
  profileDrillIn: null, // column name currently expanded in the column report table
  profileMissingness: null, // array from GET /profile/missingness
  profileDecisions: {}, // { seriesKey|ALL_SERIES: { column: 'mark_outage'|'start_after_gap'|'treat_as_missing'|'drop'|'keep' } }
  missingnessScope: null, // which series (or ALL_SERIES) the findings describe
  profileRecorded: null, // last /profile/record response
  // Phase D — split (step 12)
  splitHorizon: 3,
  splitHorizonCount: 3,
  splitHorizonUnit: "period",
  splitWindowSizes: {}, // {test_size, fold_size, n_folds} — empty means server defaults
  splitError: null,  // a rejected size/fold-count, shown inline and correctable
  splitErrorDetail: null, // the arithmetic behind a rejection, for pre-filling the boxes
  splitResult: null, // last /split response
  splitLocked: false,
  // Phase E — provenance, intermittency, missingness, outliers, variance, seasonality (steps 13-18)
  seriesOptions: null, // from GET /series-options
  provenanceSeries: null, // array from GET /provenance
  provenanceDecisions: {}, // { seriesKey: 'structural_zero'|'recording_outage'|'ambiguous' }
  provenanceApplied: false,
  deSeriesKey: null, // currently selected series across screen 12 (steps 14-18)
  intermittency: null, // last GET /intermittency response
  missingObservations: null, // last GET /missing-observations response
  outliers: null, // last GET /outliers response ({ columns: [...] })
  outlierExpandedColumn: null, // which column's point list is expanded on screen 12
  outlierSelected: {}, // { [column]: Set(dates) } -- bulk-selection for outlier treatment
  varianceResult: null, // last GET /variance response
  seasonalityResult: null, // last GET /seasonality response
  phaseEFinished: false,
  // Phase E2 — model eligibility (steps 19-21)
  eligibility: null, // last GET /eligibility response
  layers: null, // last GET /layers response: [{id, code, name, enabled, implemented, blocked_reason, ...}]
  layerGroupKeys: [], // group key columns, for layer L4's level picker
  hierarchy: null, // layer L4: {jobId, progress, result, error, forward}
  layersError: null, // a refused toggle, shown on the layers screen
  eligibilityConfigOpen: false,
  // Phase F — ML feature engineering (steps 22-27)
  featuresResult: null, // last GET /features response
  featuresFamily: null, // "linear" | "tree" -- currently shown board
  featuresConfigOpen: false,
  holidayCountries: null, // { code: [subdivs] } from GET /api/holiday-countries
  // Saved models + Predict — outside the wizard's step order: a saved
  // model outlives the session it was trained in, so Predict is reachable
  // whether or not anything has been uploaded here.
  savedModels: null,        // array from GET /api/models
  savedModelsError: null,
  saveNames: {},            // { bundleKey: draft name }
  savingKey: null,
  saveNotice: null,         // { key, name } — last successful save
  saveError: null,
  predictModelId: null,
  predictUpload: null,      // { upload_id, filename, size_label, check, model }
  predictResult: null,
  plan: null, // Plan step (layer L6): {defaults, models, settings, items, include, result, rules}
  staffing: null, // Staffing step (layer L7): {options, modelId, workload, model, interval, quantile, settings, ...}
  onlineState: {}, // model id -> GET /api/models/<id>/online (layer L3)
  onlineLoading: null,
  predictError: null,
  predictMode: "continue",
  predictHorizon: "",
  predictBusy: false,
  // Phase G — fitting, validation (steps 28-30)
  fitJobId: null,
  fitProgress: null, // { current, total, message }
  fitTiming: null,   // { elapsed, stalled_for } — seconds, from the job's own clock
  tuneTiming: null,
  refitTiming: null,
  fitResult: null, // last GET /fit/status response's `result`
  // The pooled dialog shows ANOTHER series' models without leaving the
  // one on screen, so those results are cached per key rather than going
  // through `fitResult` -- which belongs to the open series and would be
  // swapped out from under the dialog that borrowed it.
  seriesFits: {},       // {series_key: fit result}
  openPooled: null,     // which pooled booster's dialog is open
  openPanelTune: null,  // which pooled booster's PANEL SEARCH dialog is open
  pooledOpenSeries: null,   // which series is expanded inside it
  pooledOpenModel: null,    // "series|model::variant" whose folds are open
  fitSelected: null, // Set of "model::variant" keys ticked for tuning, CURRENT series
  fitCarry: null, // Set of "model::variant" keys carried to the test window, CURRENT series
  // The same two sets for every series the user has visited, so a plan
  // can be built up across a panel and run in one go. The live Sets above
  // are this entry for the current series; `saveTickPlan` writes them
  // back on every change.
  tunePlan: {}, // { seriesKey: { tune: [...], carry: [...] } }
  fitExpanded: null, // Set of "model::variant" keys whose per-fold breakdown is open
  tuneMethod: "random",
  tuneTimeout: 600, // seconds; 0 = no limit
  // The panel search gets its own, because a panel trial is a full
  // rolling walk across every covered series where a per-series trial is
  // one walk over one. Under the shared 10-minute cap a thirty-trial
  // panel search finished two.
  panelTuneMethod: "random",
  panelTuneTimeout: 1800,
  // Which pooled boosters to SEARCH. Its own list, because a panel search
  // is not any series' property: the key used to live inside a series'
  // tune list, so unticking that series' own models took the search away
  // with them.
  pooledTune: [],
  // Which configuration a pooled model ships, when it has two. The gate
  // picks one; this is the user overriding that pick.
  pooledShip: {},
  tuneJobId: null,
  tuneProgress: null,
  tuneResult: null, // steps 31+32 result: tuning outcomes, test scores, gate verdicts
  downloadSelected: null, // Set of "model::variant::config" keys ticked at step 33
  forceEnabled: null, // Set of rejected keys the user explicitly overrode
  // 32-33 and 34 across a panel. The per-series dialogs still tick
  // individual configurations; these say which SERIES and which POOLED
  // models carry forward, which is a decision about the file rather than
  // about one of its series.
  // What each series keeps, by series key. `downloadSelected` is this
  // entry for the open series; without the map, switching series at the
  // gate carried the previous one's ticks into the next one's table.
  downloadSelectedBySeries: {},
  forceEnabledBySeries: {}, // the same, for gate overrides
  featuresPooled: null, // the panel-wide feature set, for the pooled table at 22-27
  featuresPooledOpen: null, // which booster's feature set is expanded
  pooledBundles: {}, // variant -> its per-series zips, assembled on open
  pooledBundlesOpen: null,
  panelGate: null, // { series: [...], pooled: [...] } for 32-33
  gateInclude: null, // { series: Set, pooled: Set } — ticked for the refit
  panelRefitJobId: null,
  panelRefitProgress: null,
  panelRefit: null, // { series: [...], pooled: [...] } for 34
  exportInclude: null, // { series: Set, pooled: Set } — ticked for the bundles
  // Phase G — steps 34-35: refit on full history, then export
  refitJobId: null,
  refitProgress: null,
  seriesSwitching: null, // key being switched to, while its screens reload
  openSeries: {}, // { screen: seriesKey | null } — which row is expanded, per screen
  diagnosticsSummary: null, // one row per series for steps 14-18
  eligibilitySummary: null,
  pooledConfig: null,   // the pooled model's file-wide settings
  featuresSummary: null,
  // Phase 1 of panel support: one run over EVERY series, and the
  // cross-series table it produces. `fitAll` is the only place two
  // series' numbers are ever on screen together.
  fitAllJobId: null,
  fitAllProgress: null,
  fitAllTiming: null,
  fitAll: null, // { total, trained, beat_benchmark, series: [...] }
  tuneAllJobId: null,
  tuneAllProgress: null,
  tuneAllTiming: null,
  tuneAll: null, // { total, completed, promoted, series: [...] }
  refitResult: null, // step 34: one entry per checked configuration
  refitExpanded: null, // Set of keys whose forward-forecast table is open
  bundleManifest: null, // step 35: GET /bundles/manifest
  bundleExpanded: null, // Set of keys whose file listing is open
  busy: false,
  fatalError: null,
  pollWarning: null, // soft "retrying…" note; not an error
  renderError: null, // a bug drawing the screen — never a network problem
  pollLost: null, // "fit" | "tune" | "refit" -- which run can be reconnected
  maxPos: 0, // furthest PIPELINE position reached; the rail only unlocks up to it
  // Projects -- named workspaces of training runs, each resumable. Not
  // part of a run's own state: switching runs keeps these.
  projectId: null,       // the project new uploads go into; null = an unsaved scratch run
  project: null,         // GET /api/projects/<id>: the project, its runs and its models
  projects: null,        // GET /api/projects
  projectsError: null,
  projectDraft: { name: "", description: "" },
  projectEdit: null,     // { name, description } while the header is being edited
  runProjectName: null,  // the open run's project, for the tag on every step
  projectBusy: false,
  runOpening: null,      // file id being resumed
};

// A clean wizard, for a new run and as the base a resumed run is laid
// over. Taken before anything has touched `state`, so every field a run
// can set is reset -- `resetAll` lists its fields by hand and has drifted.
const INITIAL_STATE = JSON.parse(JSON.stringify(state));

function resumePolling() {
  // The job kept running while we were not listening; ask again.
  const kind = state.pollLost;
  if (!kind) return;
  state.fatalError = null;
  state.pollLost = null;
  pollFail[kind] = 0;
  state.pollWarning = "reconnecting…";
  state.busy = true;
  render();
  if (kind === "fit") pollFitStatus(++pollGen.fit);
  else if (kind === "tune") pollTuneStatus(++pollGen.tune);
  else pollRefitStatus(++pollGen.refit);
}

function resetAll() {
  Object.assign(state, {
    screen: 1,
    fileId: null,
    filename: null,
    sizeLabel: null,
    format: null,
    settings: { format: null, encoding: null, delimiter: null, header_row: 0, sheet_name: null },
    rawPreview: [],
    sheetNames: [],
    sheetRowCounts: {},
    encodingGuess: null,
    delimiterGuess: null,
    headerGuess: null,
    parsed: null,
    parseError: null,
    seasonalPeriod: 12,
    frequency: null,
    gate: null,
    roles: null,
    columnRoles: {},
    seriesStats: null,
    confirmed: null,
    cleaningReport: null,
    cleanDecisions: { dtype_decisions: {}, agg_overrides: {}, freq_override: null, truncate: true },
    cleanApplied: null,
    profileColumns: null,
    profileTarget: null,
    profileSeriesKey: null,
    profileColumnsScope: null,
    profileDrillIn: null,
    profileMissingness: null,
    profileDecisions: {},
    missingnessScope: null,
    profileRecorded: null,
    splitHorizon: 3,
    splitHorizonCount: 3,
    splitHorizonUnit: "period",
    splitWindowSizes: {},
    splitError: null,
    splitErrorDetail: null,
    splitResult: null,
    splitLocked: false,
    seriesOptions: null,
    provenanceSeries: null,
    provenanceDecisions: {},
    provenanceApplied: false,
    deSeriesKey: null,
    openSeries: {},
    diagnosticsSummary: null,
    eligibilitySummary: null,
    pooledConfig: null,
    seriesFits: {},
    openPooled: null,
    openPanelTune: null,
    pooledOpenSeries: null,
    pooledOpenModel: null,
    featuresSummary: null,
    intermittency: null,
    missingObservations: null,
    outliers: null,
    outlierExpandedColumn: null,
    outlierSelected: {},
    varianceResult: null,
    seasonalityResult: null,
    phaseEFinished: false,
    eligibility: null,
    eligibilityConfigOpen: false,
    featuresResult: null,
    featuresFamily: null,
    featuresConfigOpen: false,
    holidayCountries: null,
    fitJobId: null,
    fitProgress: null,
    fitResult: null,
    fitSelected: null,
    tunePlan: {},
    fitExpanded: null,
    tuneMethod: "random",
    tuneTimeout: 600,
    panelTuneMethod: "random",
    panelTuneTimeout: 1800,
    pooledTune: [],
    pooledShip: {},
    tuneJobId: null,
    tuneProgress: null,
    tuneResult: null,
    downloadSelected: null,
    forceEnabled: null,
    downloadSelectedBySeries: {},
    forceEnabledBySeries: {},
    featuresPooled: null,
    featuresPooledOpen: null,
    pooledBundles: {},
    pooledBundlesOpen: null,
    panelGate: null,
    gateInclude: null,
    panelRefitJobId: null,
    panelRefitProgress: null,
    panelRefit: null,
    exportInclude: null,
    busy: false,
    fatalError: null,
  });
  render();
}

// ---------------------------------------------------------------- helpers
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
/* ------------------------------------------------------- page frame ---
 * The building blocks every screen is assembled from, so all of them share
 * one shape: a page header (where you are, what this screen decides, its
 * own controls), an optional strip of headline numbers, a main column with
 * an optional side panel, and a footer bar with Back and the forward
 * action. The eyebrow is worked out here from the screen, not written by
 * each screen, so it cannot disagree with the top bar.
 */
function screenEyebrow() {
  const sc = state.screen;
  const pst = typeof PREDICT_STEPS !== "undefined" && PREDICT_STEPS.find((x) => x.screen === sc);
  if (pst) return `Predict · step ${pst.n} of ${PREDICT_STEPS.length}`;
  if (sc === 50 || sc === 51) return "Train · projects";
  const sib = ALL_STEPS.filter((x) => x.screen === sc);
  if (!sib.length) return "";
  const ph = PHASES[phaseOfScreen(sc)];
  const n = sib.length > 1 ? `steps ${String(sib[0].n).split("–")[0]}–${String(sib[sib.length - 1].n).split("–").pop()}` : `step ${sib[0].n}`;
  return `${ph ? ph.label : sib[0].phase} · ${n} of 35`;
}

/** Page header. `actions` and `meta` are trusted HTML; the rest is escaped. */
function pageHead({ title, lede = "", actions = "", eyebrow = null, meta = "" }) {
  const eb = eyebrow === null ? screenEyebrow() : eyebrow;
  const tags = state.fileId && state.screen !== 0 && !PREDICT_STEPS.some((x) => x.screen === state.screen)
    ? projectTag() : "";
  return `<header class="page-head">
    <div class="page-head-text">
      ${eb ? `<div class="page-eyebrow">${esc(eb)}${tags ? ` <span class="page-tags">${tags}</span>` : ""}</div>` : ""}
      <h1 class="page-title">${esc(title)}</h1>
      ${lede ? `<p class="page-lede">${lede}</p>` : ""}
      ${meta}
    </div>
    ${actions ? `<div class="page-actions">${actions}</div>` : ""}
  </header>`;
}

/** Headline numbers: cards in light, one compact strip in dark. */
function kpiStrip(items) {
  const list = items.filter(Boolean);
  if (!list.length) return "";
  return `<div class="kpis">${list.map((k) => `
    <div class="kpi${k.tone ? " " + k.tone : ""}">
      <div class="kpi-label">${esc(k.label)}</div>
      <div class="kpi-value">${k.html != null ? k.html : esc(k.value)}</div>
      ${k.sub ? `<div class="kpi-sub">${k.sub}</div>` : ""}
    </div>`).join("")}</div>`;
}

/** Main column with an optional side panel (stacks under it when narrow). */
function withSide(main, side) {
  if (!side) return `<div class="layout"><div class="layout-main">${main}</div></div>`;
  return `<div class="layout"><div class="layout-main">${main}</div><aside class="layout-side">${side}</aside></div>`;
}

/** A titled panel. `head` is the title text; `extra` sits at its right. */
function panel(head, body, { extra = "", flush = false, cls = "" } = {}) {
  return `<section class="panel${flush ? " flush" : ""}${cls ? " " + cls : ""}">
    ${head || extra ? `<div class="panel-head">${head ? `<h2 class="panel-title">${esc(head)}</h2>` : "<span></span>"}${extra ? `<div class="panel-extra">${extra}</div>` : ""}</div>` : ""}
    <div class="panel-body">${body}</div>
  </section>`;
}

/** The footer bar: Back on the left, the forward action on the right. */
function pageFoot(back = "", forward = "", note = "") {
  return `<div class="page-foot">
    <div class="page-foot-left">${back}</div>
    ${note ? `<div class="page-foot-note">${note}</div>` : ""}
    <div class="page-foot-right">${forward}</div>
  </div>`;
}

/** A checklist item for side panels: state is "done", "warn", "current" or "todo". */
function checkItem(stateName, title, sub = "", mark = "") {
  const m = mark || (stateName === "done" ? "✓" : stateName === "warn" ? "!" : stateName === "bad" ? "×" : "•");
  return `<li class="ck ck-${stateName}"><span class="ck-dot">${esc(m)}</span><div><div class="ck-title">${title}</div>${sub ? `<div class="ck-sub">${sub}</div>` : ""}</div></li>`;
}

function fmtNum(n) {
  return typeof n === "number" ? n.toLocaleString() : n;
}
/**
 * The server dropped its Phase G results because an earlier step changed
 * (it says so with X-Model-Results-Dropped). Drop the browser's copies too
 * and re-lock the rail past the current step, so steps 28-35 cannot show
 * -- or refit and export -- models fitted under the old split, data or
 * preparation decisions.
 */
function resetModelResults() {
  Object.assign(state, {
    fitJobId: null, fitProgress: null, fitResult: null, fitExpanded: null,
    fitAllJobId: null, fitAllProgress: null, fitAll: null,
    tuneJobId: null, tuneProgress: null, tuneResult: null,
    tuneAllJobId: null, tuneAllProgress: null, tuneAll: null,
    downloadSelected: null, forceEnabled: null,
    downloadSelectedBySeries: {}, forceEnabledBySeries: {},
    panelGate: null, gateInclude: null,
    panelRefitJobId: null, panelRefitProgress: null, panelRefit: null,
    refitJobId: null, refitProgress: null, refitResult: null, refitExpanded: null,
    exportInclude: null, pooledBundles: {}, pooledBundlesOpen: null,
    bundleManifest: null, bundleExpanded: null,
  });
  const fitPos = pipelinePos(16);
  const cur = pipelinePos(state.screen);
  if (cur !== -1 && cur < fitPos) state.maxPos = Math.min(state.maxPos || 0, fitPos);
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (res.headers.get("X-Model-Results-Dropped")) resetModelResults();
  let body = null;
  let unreadable = false;
  try {
    body = await res.json();
  } catch (_) {
    // The body did not parse. On an error response that is fine -- the
    // status carries the meaning. On a SUCCESS it is not: this used to
    // fall through and `return body`, i.e. return NULL from a 200, and
    // every caller then walked into a TypeError on the first property it
    // read. In the status poller that was `data.progress`, and it is the
    // root cause of a long chase this session:
    //
    //   - while the poller's try still wrapped everything, the TypeError
    //     was caught and reported as "lost contact with the server --
    //     retrying (1/8)". The next poll usually parsed fine, reset the
    //     failure count to zero, and the one after that threw again -- so
    //     the counter sat at (1/8) for ever while the server log showed
    //     an unbroken run of 200s;
    //   - once the poller's try was narrowed to the request alone, the
    //     same TypeError became an unhandled promise rejection, the chain
    //     died where it stood, and the page simply froze with no banner
    //     at all.
    //
    // A 200 with an unreadable body is a transport problem -- a truncated
    // response from the dev server under load -- so it is raised as one,
    // and the caller's existing retry handles it.
    unreadable = true;
  }
  if (res.ok && unreadable && res.status !== 204) {
    const err = new Error("the server replied without a readable body (truncated response)");
    err.status = 0;                   // transport-level: retry, do not treat as "gone"
    err.unreadableBody = true;
    throw err;
  }
  if (!res.ok) {
    const err = new Error((body && body.error) || `Request failed (${res.status})`);
    // Callers need to tell "the server did not answer" from "the server
    // answered, and the answer is no". The status poller in particular
    // must not retry a 404 eight times over two minutes and then promise
    // the user a run that the server has already said it does not have.
    err.status = res.status;
    // Some refusals carry the arithmetic that caused them. A screen that
    // has to offer the user the boxes to correct needs those numbers, and
    // on a first load there is no previous good response to read them off.
    if (body && body.detail) err.detail = body.detail;
    throw err;
  }
  return body;
}

// ------------------------------------------------------------ API actions
async function uploadFile(file) {
  state.busy = true;
  render();
  try {
    const fd = new FormData();
    fd.append("file", file);
    if (state.projectId) fd.append("project_id", state.projectId);
    const data = await api("/api/files", { method: "POST", body: fd });
    state.fileId = data.file_id;
    state.filename = data.filename;
    state.sizeLabel = data.size_label;
    state.format = data.format;
    state.settings = data.settings;
    state.rawPreview = data.raw_preview || [];
    state.sheetNames = data.sheet_names || [];
    state.sheetRowCounts = data.sheet_row_counts || {};
    state.encodingGuess = data.encoding_guess;
    state.delimiterGuess = data.delimiter_guess;
    state.headerGuess = data.header_guess;
    state.fatalError = null;
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function doParse() {
  state.busy = true;
  state.parseError = null;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/parse`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.settings),
    });
    state.parsed = data;
    state.settings = data.settings;
    if (data.sheet_names && data.sheet_names.length) state.sheetNames = data.sheet_names;
    if (data.sheet_row_counts) state.sheetRowCounts = data.sheet_row_counts;
    state.frequency = data.frequency || null;
    if (data.frequency && data.frequency.suggested_seasonal_period) {
      state.seasonalPeriod = data.frequency.suggested_seasonal_period;
    }
    state.gate = null;
    state.roles = null;
    state.columnRoles = {};
    await doGate();
    state.screen = 3;
  } catch (err) {
    state.parseError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function doGate() {
  const data = await api(`/api/files/${state.fileId}/gate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seasonal_period: state.seasonalPeriod }),
  });
  state.gate = data;
}

async function refreshGate() {
  state.busy = true;
  render();
  try {
    await doGate();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function loadRoles() {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/roles?seasonal_period=${state.seasonalPeriod}`);
    state.roles = data;
    state.seriesStats = data.series_stats;
    const roles = {};
    for (const c of data.columns) roles[c.name] = c.suggested_role;
    state.columnRoles = roles;
    state.screen = 4;
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function refreshSeries() {
  const dateCol = colsWithRole("date")[0] || null;
  const groupKeys = colsWithRole("group");
  try {
    const data = await api(`/api/files/${state.fileId}/series`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ date_column: dateCol, group_keys: groupKeys, seasonal_period: state.seasonalPeriod }),
    });
    state.seriesStats = data;
  } catch (err) {
    // non-fatal — leave previous stats displayed
  }
  render();
}

async function doConfirm() {
  const dateCol = colsWithRole("date")[0] || null;
  const targetCol = colsWithRole("target")[0] || null;
  if (!dateCol) return (state.fatalError = "Pick exactly one Date column before continuing."), render();
  if (!targetCol) return (state.fatalError = "Pick exactly one Target column before continuing."), render();

  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/confirm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        date_column: dateCol,
        target_column: targetCol,
        group_keys: colsWithRole("group"),
        regressors: colsWithRole("regressor"),
      }),
    });
    state.confirmed = data;
    state.screen = 5;
    state.busy = false;
    render(); // show screen 5's "looking at the confirmed data…" spinner right away —
              // the cleaning preview below can take a while on large files, and the
              // user should see the transition before that request even starts.
    await loadCleaningPreview();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Phase B: structural cleaning
async function loadCleaningPreview() {
  try {
    const data = await api(`/api/files/${state.fileId}/clean/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.cleanDecisions),
    });
    state.cleaningReport = data;
  } catch (err) {
    state.fatalError = err.message;
  }
}

async function refreshCleaningPreview() {
  state.busy = true;
  render();
  await loadCleaningPreview();
  state.busy = false;
  render();
}

function setDtypeDecision(col, decision) {
  state.cleanDecisions.dtype_decisions[col] = decision;
  refreshCleaningPreview();
}

function setAggOverride(col, fn) {
  state.cleanDecisions.agg_overrides[col] = fn;
  refreshCleaningPreview();
}

function setFreqOverride(alias) {
  state.cleanDecisions.freq_override = alias || null;
  refreshCleaningPreview();
}

function toggleTruncate() {
  state.cleanDecisions.truncate = !state.cleanDecisions.truncate;
  refreshCleaningPreview();
}

async function applyCleaning() {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/clean/apply`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.cleanDecisions),
    });
    state.cleanApplied = data;
    state.screen = 7;
    state.busy = false;
    render(); // show screen 7's loading spinner before the profile requests start
    // The series list is needed from step 10 on, not just from step 12:
    // `isPanel()` decides whether these screens draw a table at all, and
    // it cannot answer that before the list exists.
    await loadSeriesOptions();
    // Sequential, not parallel: the target panel decides which series the
    // screen opens on (the longest one), and the column cards have to
    // open on the SAME one. Fetching them together meant the cards
    // defaulted to pooled while the chart above them showed one series.
    await loadProfileTarget(null);
    await loadProfileColumns(state.profileSeriesKey || null);
    if ((state.seriesOptions || []).length > 1) await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Phase C: profiling & missingness
const ALL_SERIES = "__all__";
/** Must match ingest/global_model.GLOBAL_MODEL — the row label the
 *  backend reports as the winner when the pooled model wins. */
const GLOBAL_MODEL = "Global pooled";
/** The key of the pooled model's own row in the gate table. Not a series
 *  key, and deliberately not the pooled sentinel either -- that one means
 *  "every series at once" on the profile screens, which is a different
 *  idea from "the model trained across them". */
const POOLED_ROW = "__pooled__";

async function loadProfileColumns(seriesKey) {
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "";
    const data = await api(`/api/files/${state.fileId}/profile/columns${qs}`);
    state.profileColumns = data.columns;
    state.profileColumnsScope = data;
  } catch (err) {
    state.fatalError = err.message;
  }
}

async function loadProfileTarget(seriesKey) {
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "";
    const data = await api(`/api/files/${state.fileId}/profile/target${qs}`);
    state.profileTarget = data;
    state.profileSeriesKey = data.series_key;
  } catch (err) {
    state.fatalError = err.message;
  }
}

/** Step 10's rows. Opening one loads that scope -- a real series, or the
 *  pooled view, which is a different request rather than a filter. */
async function toggleColumnReportRow(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  state.profileDrillIn = null;   // the open column belongs to the old scope
  render();
  await changeProfileSeries(key);
}

/** Step 11's rows. Same shape, and the decisions it records are kept
 *  under the scope they were answered for. */
async function toggleMissingnessRow(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  await changeMissingnessSeries(key);
}

async function changeProfileSeries(seriesKey) {
  state.busy = true;
  state.profileDrillIn = null;   // the open card belongs to the old scope
  render();
  // One picker drives BOTH halves of step 10. They used to disagree: the
  // chart showed one series while the column cards below it pooled every
  // series in the file, on the same screen, with nothing saying so.
  //
  // The chart has no pooled view -- twenty series overplotted is not a
  // reading of anything -- so it stays on a real series while the cards
  // go pooled.
  await Promise.all([
    loadProfileColumns(seriesKey),
    seriesKey === ALL_SERIES ? Promise.resolve() : loadProfileTarget(seriesKey),
  ]);
  // The row needs the per-series diagnosis the table column shows. It is
  // the same summary steps 14-18 use, fetched once and reused.
  if (isPanel() && !state.diagnosticsSummary) await loadDiagnosticsSummary();
  state.busy = false;
  render();
}

function toggleDrillIn(column) {
  state.profileDrillIn = state.profileDrillIn === column ? null : column;
  render();
}

async function loadProfileMissingness(seriesKey, stay) {
  state.busy = true;
  render();
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "";
    const data = await api(`/api/files/${state.fileId}/profile/missingness${qs}`);
    state.profileMissingness = data.findings;
    state.missingnessScope = data;
    if (isPanel() && !state.diagnosticsSummary) await loadDiagnosticsSummary();
    if (!stay) {
      state.screen = 8;
      // Land on the table, with no dialog up. This used to open the
      // scope step 10 was showing, which was right while the panel
      // expanded the row inline -- but `open` is a dialog now, so that
      // meant arriving at step 11 behind a popup nobody asked for. The
      // scope the step answers for is `missingnessScope`, not whatever
      // row is open, so nothing downstream depends on this.
      state.openSeries[8] = null;
    }
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

/** The scope step 11 is currently answering for: a series key, or the
 *  pooled sentinel. Decisions are stored under it, because an outage in
 *  one SKU is not a statement about the other nineteen. */
function missingnessScopeKey() {
  return (state.missingnessScope && state.missingnessScope.series_key) || ALL_SERIES;
}

function profileDecisionsForScope() {
  const key = missingnessScopeKey();
  if (!state.profileDecisions[key]) state.profileDecisions[key] = {};
  return state.profileDecisions[key];
}

function setProfileDecision(column, decision) {
  profileDecisionsForScope()[column] = decision;
  render();
}

async function changeMissingnessSeries(seriesKey) {
  await loadProfileMissingness(seriesKey === ALL_SERIES ? ALL_SERIES : seriesKey, true);
}

async function recordProfileDecisions() {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/profile/record`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: missingnessScopeKey(), decisions: profileDecisionsForScope() }),
    });
    state.profileRecorded = data;
    state.screen = 9;
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Phase D: split (step 12)
async function goToSplit() {
  state.screen = 10;
  render();
  await loadSplit();
}

async function loadSplit() {
  try {
    const qs = new URLSearchParams({
      horizon_count: state.splitHorizonCount,
      horizon_unit: state.splitHorizonUnit,
      seasonal_period: state.seasonalPeriod,
    });
    for (const [k, v] of Object.entries(state.splitWindowSizes || {})) if (v) qs.set(k, v);
    const data = await api(`/api/files/${state.fileId}/split?${qs}`);
    state.splitResult = data;
    // The period count is what the pipeline uses; keep the local copy in
    // step with whatever the server derived from (count, unit).
    state.splitHorizon = data.horizon_periods;
    state.splitHorizonUnit = data.horizon_unit;
    state.splitError = null;
    state.splitErrorDetail = null;
  } catch (err) {
    // A rejected window size is a correctable input, not a dead end: keep
    // the last good split on screen and show the reason next to the box
    // the user has to change, rather than replacing the page with a fatal.
    state.splitError = err.message;
    // On a FIRST load there is no previous good split to read the boxes
    // off, so the numbers that were attempted have to come from the
    // refusal itself. Without this the screen had nothing to render and
    // sat on "computing the split..." forever.
    state.splitErrorDetail = err.detail || null;
  }
  render();
}

async function adjustSplitHorizon(delta) {
  state.splitHorizonCount = Math.max(1, state.splitHorizonCount + delta);
  state.splitLocked = false;
  await loadSplit();
}

async function setSplitHorizonUnit(unit) {
  state.splitHorizonUnit = unit;
  state.splitLocked = false;
  await loadSplit();
}

async function setSplitWindowSize(key, raw) {
  const v = parseInt(raw, 10);
  if (!Number.isFinite(v) || v < 1) return;
  state.splitWindowSizes = { ...(state.splitWindowSizes || {}), [key]: v };
  state.splitLocked = false;
  // The server owns the floor: it rejects an under-size window with the
  // reason rather than the client silently clamping, so the user is told
  // why 10 is not allowed instead of watching it snap to 60.
  await loadSplit();
}

async function lockSplit() {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/split`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        horizon_count: state.splitHorizonCount,
        horizon_unit: state.splitHorizonUnit,
        seasonal_period: state.seasonalPeriod,
        ...(state.splitWindowSizes || {}),
      }),
    });
    state.splitResult = data;
    state.splitLocked = true;
    state.splitError = null;
    state.splitErrorDetail = null;
    state.screen = 11;
    render(); // show screen 11's loading state right away
    await loadSeriesOptions();
    await loadProvenance();
  } catch (err) {
    // Same reasoning as loadSplit: a rejected configuration is correctable
    // input. Stay on the split screen with the reason attached.
    state.splitError = err.message;
    state.splitErrorDetail = err.detail || null;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Phase E: provenance (step 13)
async function loadSeriesOptions() {
  try {
    const data = await api(`/api/files/${state.fileId}/series-options`);
    state.seriesOptions = data.options;
    if (!state.deSeriesKey && data.options.length) state.deSeriesKey = data.options[0].key;
  } catch (err) {
    state.fatalError = err.message;
  }
}

async function loadProvenance() {
  try {
    const data = await api(`/api/files/${state.fileId}/provenance`);
    state.provenanceSeries = data.series;
    const decisions = {};
    for (const s of data.series) decisions[s.key] = s.decision;
    state.provenanceDecisions = decisions;
  } catch (err) {
    state.fatalError = err.message;
  }
  render();
}

async function setProvenanceDecisionAndApply(key, decision) {
  // Each pill click takes effect immediately (no separate "apply" step) --
  // this board is a per-series drill-in, not a bulk-review list, so there's
  // no batch of pending decisions to collect before committing.
  state.provenanceDecisions[key] = decision;
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/provenance`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decisions: state.provenanceDecisions }),
    });
    state.provenanceApplied = true;
    // the resolved target changed -- steps 14-18 for this series need to
    // be recomputed against it, and so does the table of every series
    await loadSeriesDiagnostics(state.deSeriesKey);
    await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

/** Answer every series that has not been answered yet, in one click.
 *  Only the undecided ones: a bulk setter that overwrote a deliberate
 *  per-series answer would be a trap, not a shortcut. */
async function setProvenanceForUndecided(decision) {
  const pending = (state.provenanceSeries || [])
    .filter((s) => s.missing > 0)
    .filter((s) => (state.provenanceDecisions[s.key] ?? s.decision) === "ambiguous");
  if (!pending.length) return;
  pending.forEach((s) => { state.provenanceDecisions[s.key] = decision; });
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/provenance`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decisions: state.provenanceDecisions }),
    });
    state.provenanceApplied = true;
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function applyProvenanceSemantics() {
  // Commits whatever the current defaults/overrides are (every series not
  // individually overridden stays "ambiguous" -- the safe default) and
  // moves on to the per-series board, where any of them can still be
  // revisited one at a time.
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/provenance`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decisions: state.provenanceDecisions }),
    });
    state.provenanceApplied = true;
    state.screen = 12;
    render(); // show screen 12's loading state right away
    await loadSeriesDiagnostics(state.deSeriesKey);
    // The table behind the opened row. Fetched once on the way in rather
    // than per step: steps 14-18 all read the same summary.
    await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Phase E: steps 14-18, per series
async function loadSeriesDiagnostics(seriesKey) {
  const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "";
  try {
    const [intermittency, missing, outliers, variance, seasonality] = await Promise.all([
      api(`/api/files/${state.fileId}/intermittency${qs}`),
      api(`/api/files/${state.fileId}/missing-observations${qs}`),
      api(`/api/files/${state.fileId}/outliers${qs}`),
      api(`/api/files/${state.fileId}/variance${qs}`),
      api(`/api/files/${state.fileId}/seasonality${qs}`),
    ]);
    state.intermittency = intermittency;
    state.missingObservations = missing;
    state.outliers = outliers;
    state.varianceResult = variance;
    state.seasonalityResult = seasonality;
  } catch (err) {
    state.fatalError = err.message;
  }
  render();
}

async function setImputationStrategy(seriesKey, column, strategy) {
  // Clicking the pill that is already in force clears the override, which
  // hands the column back to the planner's recommendation.
  const plan = (state.missingObservations?.feature_plans || []).find((f) => f.column === column);
  const next = plan && (plan.in_force || plan.strategy) === strategy && plan.chosen ? null : strategy;
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/missing-observations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: seriesKey, column, strategy: next }),
    });
    // The fill value feeds every downstream feature, so reload the board
    // rather than just this card.
    await loadSeriesDiagnostics(state.deSeriesKey);
    if (state.diagnosticsSummary) await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function setTransformMode(mode) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/features/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transform_mode: mode }),
    });
    await loadSeriesDiagnostics(state.deSeriesKey);
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function setOutlierTreatment(seriesKey, column, date, treatment) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/outliers`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: seriesKey, column, date, treatment }),
    });
    // "winsorize" changes the train data itself, which every step 16+
    // statistic is fitted on -- reload the whole board, not just the
    // outliers card, so variance/seasonality reflect the clipped value too.
    await loadSeriesDiagnostics(state.deSeriesKey);
    if (state.diagnosticsSummary) await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function setOutlierBulkTreatment(column, treatment) {
  const dates = Array.from(outlierSelectedSet(column));
  if (!dates.length) return;
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/outliers`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: state.deSeriesKey || "", column, dates, treatment }),
    });
    state.outlierSelected[column] = new Set();
    await loadSeriesDiagnostics(state.deSeriesKey);
    if (state.diagnosticsSummary) await loadDiagnosticsSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

function toggleOutlierPoint(column, date) {
  const set = outlierSelectedSet(column);
  if (set.has(date)) set.delete(date);
  else set.add(date);
  render();
}

function toggleOutlierColumn(column) {
  state.outlierExpandedColumn = state.outlierExpandedColumn === column ? null : column;
  render();
}

/** Screens that derive everything from ONE series' fit, and so cannot
 *  keep any of it when the series changes. 16-19 are steps 28-33, 20 is
 *  step 34's refit, 21 is step 35's bundles. */
const SERIES_DERIVED_SCREENS = [16, 17, 18, 19, 20, 21];

/** Drop every result computed for the series being left behind. */
function clearSeriesDerivedState() {
  state.fitResult = null;
  state.fitProgress = null;
  state.fitJobId = null;
  state.fitExpanded = null;
  state.fitTiming = null;
  state.tuneResult = null;
  state.tuneProgress = null;
  state.tuneJobId = null;
  state.tuneTiming = null;
  state.downloadSelected = null;
  state.forceEnabled = null;
  state.refitResult = null;
  state.refitProgress = null;
  state.refitJobId = null;
  state.refitExpanded = null;
  state.refitTiming = null;
  state.bundleManifest = null;
  state.bundleExpanded = null;
}

/** One row per series for steps 14-18. Reloaded whenever a decision is
 *  recorded, so the "reviewed" and "overridden" counts in the table are
 *  the same numbers the open panel is showing. */
/** One row per series for steps 19-21, and for 22-27. Both are reloaded
 *  after anything that changes what the row claims -- a shortlist tick
 *  changes the eligibility row, a features config change changes the
 *  feature counts -- so the table and the open panel agree. */
async function loadEligibilitySummary() {
  try {
    const data = await api(`/api/files/${state.fileId}/eligibility/summary`);
    state.eligibilitySummary = data.series;
  } catch (err) {
    state.fatalError = err.message;
  }
}

async function loadPooledConfig() {
  try {
    state.pooledConfig = await api(`/api/files/${state.fileId}/pooled`);
  } catch (err) {
    state.fatalError = err.message;
  }
}

/** Save the pooled model's file-wide settings. The server answers with
 *  the stored config, so the screen shows what was KEPT rather than what
 *  was asked for -- it refuses an empty pool, and a row that still
 *  claimed the tick had gone would be lying about the next run. */
async function savePooledConfig(patch) {
  state.busy = true;
  render();
  try {
    state.pooledConfig = await api(`/api/files/${state.fileId}/pooled`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    invalidateFeatures();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

function togglePooledSearch(variant) {
  const cur = new Set(state.pooledTune || []);
  if (cur.has(variant)) cur.delete(variant);
  else cur.add(variant);
  state.pooledTune = [...cur];
  render();
}

function togglePooledEstimator(name) {
  const cur = new Set((state.pooledConfig || {}).estimators || []);
  if (cur.has(name)) cur.delete(name); else cur.add(name);
  if (!cur.has(name)) {
    dropPooledFromPlan(name);
    state.pooledTune = (state.pooledTune || []).filter((v) => v !== name);
  }
  savePooledConfig({ estimators: [...cur] });
}

/**
 * A booster taken out of the pool leaves the tuning plan with it.
 *
 * The two live in different places -- the pool is `pooledConfig`, the
 * search is a key in each series' tune list -- and nothing joined them,
 * so unticking a pooled model at 28-30 removed it from the run while
 * "Panel searches · 1" went on offering a search for a model that was no
 * longer being fitted. The run would then have searched it anyway.
 */
function dropPooledFromPlan(variant) {
  const key = `${GLOBAL_MODEL}::${variant}`;
  Object.values(state.tunePlan || {}).forEach((v) => {
    v.tune = (v.tune || []).filter((k) => k !== key);
    v.carry = (v.carry || []).filter((k) => k !== key);
  });
  if (state.fitSelected) state.fitSelected.delete(key);
  if (state.fitCarry) state.fitCarry.delete(key);
}

function togglePooledSeries(key) {
  const rows = ((state.pooledConfig || {}).series || []);
  const keep = rows.filter((r) => (r.key === key ? !r.in_pool : r.in_pool)).map((r) => r.key);
  savePooledConfig({ series: keep });
}

/**
 * Include or exclude a whole series from the run.
 *
 * Unticking records an EMPTY selection for that series, which the fit
 * context reads as "not running" and reports as such -- distinct from
 * never having touched it, which still means "everything eligible".
 * Re-ticking restores every eligible row rather than whatever was
 * checked before: remembering a set the user deliberately emptied would
 * resurrect choices they cannot see.
 */
async function toggleSeriesInRun(key) {
  // A pooled row carries a booster, not a series. Routed here because it
  // sits in the same RUN column and ticking it means the same thing --
  // "this competes" -- and a second control for the same gesture would
  // be a second thing to learn.
  if (key.startsWith(POOLED_ROW)) {
    togglePooledEstimator(key.slice(POOLED_ROW.length));
    return;
  }
  const row = (state.eligibilitySummary || []).find((r) => r.series_key === key);
  const turningOn = !(row && row.selected > 0);
  state.busy = true;
  render();
  try {
    let ids = [];
    if (turningOn) {
      const data = await api(`/api/files/${state.fileId}/eligibility?series=${encodeURIComponent(key)}`);
      ids = (data.rows || [])
        .filter((r) => r.status === "eligible" || r.status === "degraded")
        .map((r) => `${r.model}::${r.variant}`);
    }
    await api(`/api/files/${state.fileId}/eligibility/select`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: key, selected: ids }),
    });
    invalidateFeatures();
    await loadEligibilitySummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function loadFeaturesSummary() {
  try {
    const data = await api(`/api/files/${state.fileId}/features/summary`);
    state.featuresSummary = data.series;
    // The pooled model's feature set rides along on the same request: it
    // is one set for the whole panel, so a second round trip per series
    // would ask the same question six times.
    state.featuresPooled = data.pooled || null;
  } catch (err) {
    state.fatalError = err.message;
  }
}

/**
 * Forget every feature report built from the old series/model selection.
 *
 * The features table is fetched once and then reused, so ticking a
 * different set of series at 19-21 and coming forward again showed the
 * features of the set that was ticked first. Dropping the cache makes
 * the next visit to 22-27 ask the server, which already builds from the
 * current selection.
 */
function invalidateFeatures() {
  state.featuresSummary = null;
  state.featuresPooled = null;
  state.featuresResult = null;
}

/**
 * Refresh what a screen shows when it is entered by Back, Next or the
 * rail. Those routes used to change `state.screen` and nothing else, so a
 * screen whose inputs had changed behind it kept its old results -- or,
 * with nothing cached, spun on "generating features…" forever.
 */
async function enterScreen(target) {
  state.screen = target;
  render();
  if (target === 13) {
    state.eligibilitySummary = null;
    await loadEligibility(state.deSeriesKey);
  } else if (target === 15 && !state.featuresResult) {
    await loadFeatures(state.deSeriesKey, null);
  } else if (target === 31) {
    await loadLayers();
  }
}

async function toggleEligibilityRowOpen(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  if (key !== state.deSeriesKey) {
    state.deSeriesKey = key;
    await loadEligibility(key);
  }
  render();
}

async function toggleFeaturesRowOpen(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  if (key !== state.deSeriesKey || !state.featuresResult) {
    state.deSeriesKey = key;
    await loadFeatures(key, null);
  }
  render();
}

async function loadDiagnosticsSummary() {
  try {
    const data = await api(`/api/files/${state.fileId}/diagnostics/summary`);
    state.diagnosticsSummary = data.series;
  } catch (err) {
    state.fatalError = err.message;
  }
}

/**
 * Expand one series' row, which means loading that series.
 *
 * The request is the same one the dropdown used to make. What changed is
 * that the other series stay on screen while it runs, and the row that
 * is loading says so rather than the whole screen going blank.
 */
/** Shut whichever series dialog is open on this screen. */
/**
 * Every state key that can hold an open dialog, outside `openSeries`.
 *
 * One list, because keeping it in three places got it wrong twice: a
 * dialog whose key is missing cannot be closed by Close, by Esc or by a
 * click on the backdrop, and the scrim then swallows every later click on
 * the page. Anything that opens a dialog from its own key belongs here.
 */
const DIALOG_STATE_KEYS = [
  "openPooled", "pooledOpenSeries", "pooledOpenModel",
  "openPanelTune", "featuresPooledOpen",
];

function closeSeriesModal() {
  state.openSeries[state.screen] = null;
  DIALOG_STATE_KEYS.forEach((k) => { state[k] = null; });
  render();
}

async function toggleSeriesRow(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  if (key !== state.deSeriesKey) {
    state.deSeriesKey = key;
    state.outlierExpandedColumn = null;
    state.outlierSelected = {};
    await loadSeriesDiagnostics(key);
  }
  render();
}

async function changeDeSeries(key) {
  const derived = SERIES_DERIVED_SCREENS.includes(state.screen);
  state.deSeriesKey = key;
  state.outlierExpandedColumn = null;
  state.outlierSelected = {};
  state.busy = true;
  // Clear BEFORE the awaits, not after them. `deSeriesKey` changes on the
  // first line and the render below used to paint immediately, so for the
  // whole duration of the network calls the previous series' results sat
  // on screen under the NEW series' name -- the same wrong reading the
  // guard further down exists to prevent, just for a second or two
  // instead of permanently. On a 20-series panel that window is the one
  // chance to misread a forecast as belonging to the series named above
  // it.
  if (derived) {
    clearSeriesDerivedState();
    state.screen = 16;
  }
  // Set on every screen, not only the fit-derived ones. Steps 10-15 also
  // reload from the server when the series changes, and without this they
  // sat showing the PREVIOUS series' profile, outliers and features under
  // the new series' name for the whole of those requests -- the same
  // misreading the derived screens already guard against, on the screens
  // where the numbers are easiest to mistake for the new series'.
  state.seriesSwitching = key;
  render();
  await loadSeriesDiagnostics(key);
  if (state.screen === 13) await loadEligibility(key);
  if (state.screen === 15) await loadFeatures(key, null);
  // Screens 16-21 all carry a series picker, and everything from 17 on is
  // derived from one series' fit. Switching series there has to discard
  // the tuning/gate/selection/refit results outright -- leaving them on
  // screen would show the previous series' numbers under the new series'
  // name -- and restart from the base validation, since the new series
  // has no fit of its own yet.
  //
  // The range used to stop at 19, so steps 34 and 35 were left out even
  // though both draw the same picker. Switching series on the refit
  // screen relabelled the heading and left the table untouched: a panel
  // of 20 store-product series showed ONE series' forecast under every
  // name, and the numbers looked plausible enough not to question --
  // 48.29 for a series averaging 58, presented as a series averaging 102.
  // The backend was never at fault; its refit state is keyed by series
  // and was simply never asked for the new one.
  if (derived) {
    // The state was cleared before the awaits; all that is left is to get
    // this series' fit on screen. After a batch run the server already
    // has it, so ask before refitting -- a refit here would discard a
    // finished result and spend minutes recomputing the same numbers.
    //
    // `seriesSwitching` is cleared only once there is something to draw.
    // Clearing it before the fit would drop the loader and fall through
    // to step 28's empty state, which reads as though the run was lost.
    let adopted = false;
    try {
      adopted = await adoptStoredFit(key);
    } catch (err) {
      state.fatalError = err.message;
    }
    if (adopted) {
      // A step 32 table for this series may already exist too, from the
      // batch run. Fetch it so the gate and selection screens are
      // reachable without re-tuning; a 404 just means not tuned yet.
      try {
        await adoptStoredTune(key);
      } catch (err) {
        state.fatalError = err.message;
      }
      state.seriesSwitching = null;
      state.busy = false;
      render();
      return;
    }
    // The batch already tried this series and it produced nothing. Firing
    // the same fit again would spend the same minutes reaching the same
    // refusal; the summary row already says why, so show that instead.
    const batchRow = (state.fitAll && (state.fitAll.series || []).find((r) => (r.series_key || "") === (key || ""))) || null;
    if (batchRow && batchRow.status !== "ok") {
      state.seriesSwitching = null;
      state.busy = false;
      render();
      return;
    }
    state.seriesSwitching = null;
    await startFit();
    return;
  }
  state.seriesSwitching = null;
  state.busy = false;
  render();
}

async function finishPhaseE() {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/prepare/finish`, { method: "POST" });
    state.phaseEFinished = true;
    // Step 18.5 sits between Phase E and step 19: which layers are on
    // decides which rows step 20 builds.
    state.screen = 31;
    render();
    await loadLayers();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Optimisation layers (step 18.5)
async function loadLayers() {
  try {
    const lj = await api(`/api/files/${state.fileId}/layers`);
    state.layers = lj.layers;
    state.layerGroupKeys = lj.group_keys || [];
    state.layersError = null;
  } catch (err) {
    state.fatalError = err.message;
  }
  render();
}

async function toggleLayer(id) {
  const layer = (state.layers || []).find((l) => l.id === id);
  if (!layer || layer.blocked_reason) return;
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/layers`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ layers: { [id]: { enabled: !layer.enabled } } }),
    });
    state.layers = data.layers;
    state.layerGroupKeys = data.group_keys || state.layerGroupKeys;
    state.layersError = null;
    // Step 20's rows depend on this (L1 adds hybrid rows).
    state.eligibility = null;
    state.eligibilitySummary = null;
    invalidateFeatures();
  } catch (err) {
    state.layersError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function continueFromLayers() {
  state.screen = 13;
  render(); // show screen 13's loading state right away
  // Decisions at 14-18, and the layers just chosen, change what each
  // series is eligible for.
  state.eligibilitySummary = null;
  invalidateFeatures();
  await loadEligibility(state.deSeriesKey);
}

function renderLayersScreen() {
  const layers = state.layers;
  if (!layers) return `<div class="card"><div class="subtle">Loading layers…</div></div>`;
  const on = layers.filter((l) => l.enabled);
  const cards = layers.map((l) => {
    const blocked = !!l.blocked_reason;
    const status = blocked ? `<span class="pill small amber">${esc(l.blocked_reason)}</span>`
      : l.enabled ? `<span class="status-badge eligible">On</span>` : `<span class="status-badge">Off</span>`;
    return `
      <section class="layer-card${blocked ? " blocked" : ""}${l.enabled ? " on" : ""}">
        <div class="layer-card-head">
          <div>
            <div class="layer-kicker">${esc(l.code)} · ${esc(l.where)}</div>
            <h3 class="layer-name">${esc(l.name)}</h3>
          </div>
          <button type="button" class="sw" role="switch"
                  aria-checked="${l.enabled ? "true" : "false"}"
                  aria-label="${l.enabled ? "Turn off" : "Turn on"} ${esc(l.name)}"
                  data-action="layer-toggle" data-id="${esc(l.id)}"
                  ${blocked || state.busy ? "disabled" : ""}></button>
        </div>
        <p class="layer-desc">${esc(LAYER_BLURBS[l.id] || "")}</p>
        <div class="layer-status">${status}</div>
        ${l.id === "hierarchy" && !blocked ? renderLevelPicker(l) : ""}
      </section>`;
  }).join("");
  return `
    ${pageHead({ title: "Optimisation layers",
      lede: "Each layer is optional. It adds a candidate or a view that competes in steps 28–35 like any other model; the standard models always stay in the tables, so you can compare with and without before choosing.",
      meta: `<div class="page-meta">${on.length} of ${layers.length} on${on.length ? " · " + on.map((l) => esc(l.name)).join(" · ") : " · everything off: the run is the same as without layers"}</div>` })}
    ${state.layersError ? `<div class="banner error" role="alert" style="margin-bottom:12px">${esc(state.layersError)}</div>` : ""}
    <div class="layer-grid">${cards}</div>
    ${pageFoot(`<button class="pill ghost" data-action="goto-screen" data-screen="27">← Back</button>`,
      `<button class="pill dark" data-action="layers-continue" ${state.busy ? "disabled" : ""}>Continue to eligibility →</button>`,
      `${on.length} of ${layers.length} layers on · changing a layer after fitting clears the fitting results`)}`;
}

/** Layer L4's levels: which group-key columns sit above the series, top
 *  first (in group-key order). Total is always on top; the full key is
 *  always the bottom, so not every column can be ticked. */
function renderLevelPicker(l) {
  const keys = state.layerGroupKeys || [];
  if (keys.length < 2) {
    return `<div class="mono-note" style="margin-top:8px">Levels: Total → series. Add a second group key at step 5 (e.g. category before sku) to get a middle level.</div>`;
  }
  const chosen = new Set((l.settings && l.settings.levels) || []);
  const path = ["Total", ...keys.filter((k) => chosen.has(k)), "series"].join(" → ");
  return `
    <div style="margin-top:10px">
      <div class="mono-note">Upper levels (group keys, top first):</div>
      <div class="pill-row" style="margin-top:4px">
        ${keys.slice(0, -1).map((k) => `<label class="mono-note"><input type="checkbox" data-action="layer-level" data-key="${esc(k)}"
            ${chosen.has(k) ? "checked" : ""} ${state.busy ? "disabled" : ""}> ${esc(k)}</label>`).join("")}
      </div>
      <div class="mono-note" style="margin-top:4px">Hierarchy: <b>${esc(path)}</b></div>
    </div>`;
}

async function setHierarchyLevels(levels) {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/layers`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ layers: { hierarchy: { levels } } }),
    });
    state.layers = data.layers;
    state.hierarchy = null;
  } catch (err) {
    state.layersError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- layer L4 on the panel fit screen
let layersRequested = false;
function renderHierarchyCard() {
  if (!state.layers && state.fileId && !layersRequested) { layersRequested = true; loadLayers(); }
  const layer = (state.layers || []).find((l) => l.id === "hierarchy");
  if (!layer || !layer.enabled) return "";
  const h = state.hierarchy || {};
  const r = h.result;
  const n = (v) => (v == null ? "—" : v.toFixed(2));
  let table = "";
  if (r) {
    const methods = r.methods_order || [];
    const levelLabel = (lv) => (lv === "series" ? "Series (bottom)" : lv === "Total" ? "Total" : `By ${lv}`);
    const best = (lv) => Math.min(...methods.map((m) => r.methods[m][lv] ?? Infinity));
    table = `
      <div class="elig-table-wrap" style="margin-top:10px"><table class="elig-table">
        <thead><tr><th>Level</th><th>Each level on its own</th>
          ${methods.map((m) => `<th>${esc(r.method_labels[m])}${r.method === m ? " ✓" : ""}</th>`).join("")}</tr></thead>
        <tbody>${r.levels.map((lv) => `<tr><td><b>${esc(levelLabel(lv))}</b></td><td>${n(r.base[lv])}</td>
          ${methods.map((m) => {
            const v = r.methods[m][lv];
            const worse = v != null && r.base[lv] != null && v > r.base[lv];
            return `<td class="${v === best(lv) ? "ok" : ""}">${n(v)}${worse ? ` <span class="mono-note bad">worse</span>` : ""}</td>`;
          }).join("")}</tr>`).join("")}
          <tr><td><b>Mean over levels</b></td><td>${n(r.base_overall)}</td>
            ${methods.map((m) => `<td><b>${n(r.overall[m])}</b></td>`).join("")}</tr>
        </tbody></table></div>
      <div class="mono-note" style="margin-top:6px">Honest MASE per level (each fold reconciled using only earlier folds; lower is better).
        ${r.method_auto ? "Picked" : "Pinned to"} <b>${esc(r.method_labels[r.method])}</b>${
          r.method_auto && r.best_method !== r.method ? ` — within 0.5% of the best (${esc(r.method_labels[r.best_method])}), so the simpler method is kept` : ""}.
        Upper levels are forecast with ETS; each series uses its best step 30 model.</div>
      ${r.beats_base ? `<div class="banner ok" style="margin-top:8px">The levels now add up <b>and</b> are more accurate on average (${n(r.overall[r.method])} vs ${n(r.base_overall)}).</div>`
        : `<div class="banner warn" style="margin-top:8px">The levels now add up, but on this data that costs a little accuracy on average (${n(r.overall[r.method])} vs ${n(r.base_overall)} on their own). Use it when coherent plans matter more than the last bit of accuracy.</div>`}`;
  }
  const fwd = h.forward;
  return `
    <div class="card" style="margin-top:14px">
      <div class="title-row">
        <div>
          <h3 style="margin:0">Make levels add up <span class="mono-note">(layer L4)</span></h3>
          <div class="mono-note">Reconciles every level so series add up to each group and to the total, then shows per level whether it helped.</div>
        </div>
        <button class="pill dark" data-action="hierarchy-run" ${h.jobId || state.busy ? "disabled" : ""}>
          ${h.jobId ? `reconciling… ${h.progress && h.progress.total ? Math.round(100 * h.progress.current / h.progress.total) + "%" : ""}` : r ? "Run again" : "Reconcile levels"}</button>
      </div>
      ${h.error ? `<div class="banner error" style="margin-top:8px">${esc(h.error)}</div>` : ""}
      ${table}
      ${r ? `<div class="pill-row" style="margin-top:10px">
        <button class="pill ghost" data-action="hierarchy-forward" ${state.busy ? "disabled" : ""}>Reconciled forward forecast (after step 34)</button>
        ${fwd ? `<span class="mono-note">${fwd.dates.length} dates × ${fwd.nodes.length} nodes · method ${esc(r.method_labels[fwd.method])}</span>
          <button class="pill ghost" data-action="hierarchy-download">Download CSV</button>` : ""}
      </div>` : ""}
    </div>`;
}

async function runHierarchy() {
  state.hierarchy = { ...(state.hierarchy || {}), error: null, progress: null };
  try {
    const { job_id } = await api(`/api/files/${state.fileId}/hierarchy/start`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    state.hierarchy.jobId = job_id;
    render();
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      const st = await api(`/api/files/${state.fileId}/hierarchy/status?job_id=${job_id}`);
      state.hierarchy.progress = st.progress;
      if (st.status === "running") { render(); continue; }
      state.hierarchy.jobId = null;
      if (st.status === "done" && st.result && !st.result.error) state.hierarchy.result = st.result;
      else state.hierarchy.error = (st.result && st.result.error) || st.error || "reconciliation failed";
      break;
    }
  } catch (err) {
    state.hierarchy.jobId = null;
    state.hierarchy.error = err.message;
  }
  render();
}

async function loadHierarchyForward() {
  try {
    state.hierarchy.forward = await api(`/api/files/${state.fileId}/hierarchy/forecast`);
    state.hierarchy.error = null;
  } catch (err) {
    state.hierarchy.error = err.message;
  }
  render();
}

const LAYER_BLURBS = {
  hybrid: "Tree models also get a hybrid row: a trend line fitted on each fold's training rows, and the tree learns what the trend misses. The forecast adds the two, so it keeps following a trend instead of flattening out.",
  intervals: "Prediction bands built from each model's real validation errors at every horizon, reported as P10 / P50 / P90.",
  ensemble: "Blends the strongest models with weights that are at least 0 and add to 1 — the best of equal, inverse-error and optimised weights on validation. Members are picked automatically, with a manual override.",
  online: "After deployment, moves weight toward the models that were right recently each time new actuals arrive.",
  hierarchy: "Forecasts every level of the hierarchy your group keys form (e.g. Total → category → sku) and adjusts them so the levels add up exactly. Shown per level, including where it got worse.",
  decision: "Turns calibrated forecasts and your costs into order quantities.",
};

// ------------------------------------------------- Phase E2: model eligibility (steps 19-21)
async function loadEligibility(seriesKey) {
  const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "";
  try {
    state.eligibility = await api(`/api/files/${state.fileId}/eligibility${qs}`);
    if (isPanel() && !state.eligibilitySummary) await loadEligibilitySummary();
    if (isPanel() && !state.pooledConfig) await loadPooledConfig();
  } catch (err) {
    state.fatalError = err.message;
  }
  render();
}

async function toggleEligibilityRow(id) {
  const el = state.eligibility;
  if (!el) return;
  const row = el.rows.find((r) => r.id === id);
  if (!row || !(row.status === "eligible" || row.status === "degraded")) return;
  const current = new Set(el.selected);
  if (current.has(id)) current.delete(id);
  else current.add(id);
  await postEligibilitySelection(Array.from(current));
}

async function setEligibilitySelectionAll(selectAll) {
  const el = state.eligibility;
  if (!el) return;
  const ids = selectAll
    ? el.rows.filter((r) => r.status === "eligible" || r.status === "degraded").map((r) => r.id)
    : [];
  await postEligibilitySelection(ids);
}

async function postEligibilitySelection(ids) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/eligibility/select`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: state.deSeriesKey || "", selected: ids }),
    });
    invalidateFeatures();
    await loadEligibility(state.deSeriesKey);
    // The row's "3 of 7 selected" is the same count the panel below it
    // shows, so it moves with every tick.
    if (state.eligibilitySummary) await loadEligibilitySummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function updateEligibilityConfig(partial) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/eligibility/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(partial),
    });
    invalidateFeatures();
    if (state.eligibilitySummary) await loadEligibilitySummary();
    await loadEligibility(state.deSeriesKey);
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

function toggleEligibilityConfig() {
  state.eligibilityConfigOpen = !state.eligibilityConfigOpen;
  render();
}

async function continueFromEligibility() {
  const hasMlCandidate = state.eligibility && state.eligibility.ml_eligible && state.eligibility.ml_eligible.length > 0;
  if (!hasMlCandidate) {
    // Phase F is ML-branch only -- skipped entirely when the eligible set
    // is classical-only, per spec. Phase G still runs (both branches
    // converge there) using whatever's eligible -- classical only, here.
    await goToPhaseG();
    return;
  }
  state.screen = 15;
  invalidateFeatures();
  render();
  await loadHolidayCountries();
  await loadFeatures(state.deSeriesKey, null);
}

// ------------------------------------------------- Phase F: ML feature engineering (steps 22-27)
async function loadHolidayCountries() {
  if (state.holidayCountries) return;
  try {
    const data = await api("/api/holiday-countries");
    state.holidayCountries = data.countries;
  } catch (err) {
    state.holidayCountries = {};
  }
}

async function loadFeatures(seriesKey, family) {
  const qs = new URLSearchParams();
  if (seriesKey) qs.set("series", seriesKey);
  if (family) qs.set("family", family);
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/features?${qs.toString()}`);
    state.featuresResult = data;
    state.featuresFamily = data.skipped ? null : data.family;
    if (isPanel() && !state.featuresSummary) await loadFeaturesSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

async function changeFeaturesFamily(family) {
  await loadFeatures(state.deSeriesKey, family);
}

async function updateFeaturesConfig(partial) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/features/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(partial),
    });
    await loadFeatures(state.deSeriesKey, state.featuresFamily);
    // These settings apply to every series, so every row's counts move
    // with them -- a known-ahead toggle changes the exogenous features
    // of all twenty.
    if (state.featuresSummary) await loadFeaturesSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

/**
 * Patch the POOLED feature config.
 *
 * Not `updateFeaturesConfig` with a flag: that one reloads the open
 * series' feature report as well, and the pooled set has no open series.
 * Only the summary is reloaded, which is what holds the pooled report.
 */
async function updatePooledFeaturesConfig(partial) {
  state.busy = true;
  render();
  try {
    await api(`/api/files/${state.fileId}/pooled/features-config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(partial),
    });
    await loadFeaturesSummary();
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

function toggleFeaturesConfig() {
  state.featuresConfigOpen = !state.featuresConfigOpen;
  render();
}

async function continueFromFeatures() {
  await goToPhaseG();
}

// ------------------------------------------------- Phase G: fitting, validation (steps 28-30)
const FIT_POLL_INTERVAL_MS = 1500;

// Each status poller is a self-rescheduling setTimeout chain with no
// handle, so nothing could ever stop one. Start a run, go Back, start it
// again, and the first chain keeps ticking forever -- every re-run added
// a permanent extra request stream at 1.5s, and enough of them exhaust
// the browser's sockets (net::ERR_NO_BUFFER_SPACE) long before anything
// looks wrong on screen. A generation counter retires the old chain: a
// tick whose generation is no longer current simply stops.
const pollGen = { fit: 0, fitAll: 0, tune: 0, tuneAll: 0, refit: 0 };

// A failed poll used to be fatal: the catch set `fatalError`, cleared
// `busy` and returned WITHOUT rescheduling. So one dropped request --
// a blip, a sleeping laptop, a socket the browser could not allocate --
// permanently abandoned a job that was still running happily on the
// server. On a half-hour RandomForest tune that means the work finishes
// and the answer is unreachable, with "Failed to fetch" on screen.
//
// Polling is now retried with backoff, and giving up keeps the job id so
// the run can be picked back up rather than restarted.
const pollFail = { fit: 0, fitAll: 0, tune: 0, tuneAll: 0, refit: 0 };
const MAX_POLL_FAILS = 8;          // ~2 minutes of outage before giving up
const POLL_BACKOFF_CAP_MS = 30000;

function pollBackoffMs(fails) {
  return Math.min(POLL_BACKOFF_CAP_MS, FIT_POLL_INTERVAL_MS * 2 ** (fails - 1));
}

// Which poll chain put the current "retrying…" banner on screen, as
// `kind:generation`.
//
// Every poller opens with `if (!state.jobId || gen !== pollGen[kind])
// return;` -- a silent return, taken whenever the chain has been retired:
// `goToPhaseG` clears the job id before starting a new run, and both it
// and `resumePolling` bump the generation. A retry queued just before any
// of that fires, hits the guard and dies there, and `state.pollWarning`
// was left exactly as it was. The banner then sat on screen indefinitely
// with nothing polling behind it, frozen at whatever count it had reached
// -- reported from a real session as "retrying (1/8)" for a long time,
// and reproduced as 60 seconds with zero further requests.
//
// A chain now owns its banner and takes it down when it dies. Ownership
// is checked so a chain cannot clear a banner a LATER chain has put up.
let pollWarningOwner = null;

function pollWarn(kind, gen, text) {
  state.pollWarning = text;
  pollWarningOwner = `${kind}:${gen}`;
}

/** Called by a poll chain that is stopping, for any reason. */
function endPollChain(kind, gen) {
  if (pollWarningOwner !== `${kind}:${gen}`) return false;
  state.pollWarning = null;
  pollWarningOwner = null;
  return true;
}

function pollSucceeded(kind, gen) {
  pollFail[kind] = 0;
  if (state.pollWarning) {
    state.pollWarning = null;
    pollWarningOwner = null;
    state.pollLost = null;
  }
}

/**
 * A 4xx is the server answering, not the server being unreachable.
 *
 * `404 Unknown file_id` after a restart means the upload session and every
 * job in it are gone. Retrying that is pointless, and the retry ladder
 * used to spend two minutes on it while telling the user seven times that
 * "the run is still going on the server; nothing is lost" -- then offer a
 * Reconnect button whose request 404s the same way. Both statements were
 * hard-coded; neither was ever checked against what came back.
 *
 * 408 and 429 are the exceptions: those really are "ask me again".
 */
function isGoneForever(err) {
  return err && err.status >= 400 && err.status < 500
    && err.status !== 408 && err.status !== 429;
}

/** Returns true when the caller should stop; false once a retry is queued. */
function pollFailed(kind, gen, err, retry) {
  if (gen !== pollGen[kind]) {                 // superseded by a newer chain
    if (endPollChain(kind, gen)) render();
    return true;
  }
  pollFail[kind] += 1;
  if (!isGoneForever(err) && pollFail[kind] < MAX_POLL_FAILS) {
    pollWarn(kind, gen, `lost contact with the server — retrying (${pollFail[kind]}/${MAX_POLL_FAILS})`);
    // Queue the retry BEFORE painting. render() is the one call here that
    // can throw, and a throw after this point used to end the chain for
    // good -- the poller stopped with no request, no error and no way
    // back, which reads exactly like the job dying.
    setTimeout(retry, pollBackoffMs(pollFail[kind]));
    render();
    return false;
  }
  state.pollWarning = null;
  pollWarningOwner = null;
  state.busy = false;
  if (isGoneForever(err)) {
    // Nothing to reconnect to, so do not offer it.
    state.pollLost = null;
    state.fatalError = `This run is no longer on the server — ${err.message} `
      + `The server was restarted, or the session expired. Results cannot be recovered `
      + `from here, and reconnecting would ask for the same missing run. Upload the file `
      + `again to start over; every choice you made up to this point will need making again.`;
  } else {
    state.pollLost = kind;
    state.fatalError = `Could not reach the server while tracking this run (${err.message}). `
      + `The server never answered, so the job may well still be going — use Reconnect to `
      + `ask again.`;
  }
  render();
  return true;
}

async function goToPhaseG() {
  state.screen = 16;
  state.fitResult = null;
  state.fitJobId = null;
  state.fitProgress = null;
  render();
  // On a panel, do not start fitting one arbitrary series on arrival.
  // Auto-fitting the series that happens to be in the dropdown is exactly
  // the behaviour the all-series run exists to replace: it spends the
  // first minutes on one of twenty, and -- because it holds `busy` --
  // leaves the "Train all" button disabled for the whole of them. Offer
  // the choice instead; a single series has no choice to offer, so it
  // still starts straight away.
  if ((state.seriesOptions || []).length > 1) {
    // Something may already be on the server from an earlier visit.
    try {
      if (await adoptStoredFit(state.deSeriesKey)) render();
    } catch (err) {
      state.fatalError = err.message;
      render();
    }
    return;
  }
  await startFit();
}

async function startFit() {
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/fit/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: state.deSeriesKey || null }),
    });
    state.fitJobId = data.job_id;
    pollFitStatus(++pollGen.fit);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

/**
 * Draw the screen without letting a drawing bug masquerade as a network
 * failure.
 *
 * Every status poller used to wrap BOTH the fetch and the `render()` that
 * follows it in one try/catch whose handler is `pollFailed`. So an
 * exception thrown while drawing the screen -- a bug in this file, with
 * nothing to do with the network -- was reported to the user as "lost
 * contact with the server", on a poll that had in fact returned 200.
 *
 * Reported from a real session and matching it exactly: status polls
 * returning 200 every two seconds in the server log, the progress line
 * frozen (because `render` never finished), and the counter pinned at
 * "(1/8)" -- each cycle's success reset the failure count to zero, and
 * each cycle's render threw it straight back to one, forever.
 */
function safeRender() {
  try {
    render();
    return true;
  } catch (err) {
    console.error("render failed", err);
    if (state.renderError) return false;     // already showing one; do not loop
    state.renderError = err && err.message ? err.message : String(err);
    try {
      render();
    } catch (_) {
      // The error screen will not draw either -- whatever is broken is in
      // the shell, not one card. Without this the page keeps showing its
      // last good frame forever: a progress line whose numbers have
      // stopped moving, and no banner, because the banner needs the very
      // render that is failing. Write plain markup straight into the
      // mount instead, bypassing render() entirely.
      const mount = document.getElementById("screen");
      if (mount) {
        mount.innerHTML =
          '<div class="banner error">This screen failed to draw: ' + esc(state.renderError) +
          '. That is a bug in the app — your run is unaffected and, if it was still going, ' +
          'it is still going on the server. The browser console has the stack. Reload the ' +
          'page to get back to a working screen.</div>';
      }
    }
    return false;
  }
}

/**
 * How long the current step has been running, from the job's own clock.
 *
 * One SARIMA search is up to 36 model fits on the full window, so a step
 * legitimately sitting for minutes is normal -- but the screen showed a
 * spinner and a count that did not move, which is indistinguishable from
 * a hung job. Reported as "stuck at the last step for so long, don't know
 * the status" on a run that completed normally.
 *
 * This says nothing is wrong. It says how long, so the difference between
 * working and stuck is visible at all.
 */
function stepElapsedNote(timing) {
  if (!timing || !Number.isFinite(timing.stalled_for)) return "";
  const s = Math.floor(timing.stalled_for);
  if (s < 45) return "";                       // ordinary step; no need to say
  const mins = Math.floor(s / 60);
  const label = mins >= 1 ? `${mins} min` : `${s}s`;
  const total = Number.isFinite(timing.elapsed)
    ? ` · ${Math.floor(timing.elapsed / 60)} min for the whole run` : "";
  const long = s >= 600
    ? ` — a single model search can take this long on a few thousand rows, but if it does not
        move at all you can leave this page and the run keeps going on the server`
    : "";
  return `<div class="mono-note" style="margin-top:6px">${esc(label)} on this step${esc(total)}${long}</div>`;
}

/**
 * Train every series in one run.
 *
 * Nothing new is computed here: the batch calls the same base validation
 * the single-series button calls, series by series, so a row in the
 * summary table and a hand-run fit of that series are the same numbers.
 * What is new is that all of them survive at once -- `fit_results` was
 * always keyed by series on the server, and only ever held one entry
 * because only one series was ever fitted.
 */
async function startFitAll() {
  state.busy = true;
  state.fitAll = null;
  state.fitAllProgress = null;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/fit-all/start`, { method: "POST" });
    state.fitAllJobId = data.job_id;
    pollFitAllStatus(++pollGen.fitAll);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

async function pollFitAllStatus(gen) {
  if (!state.fitAllJobId || gen !== pollGen.fitAll) {
    if (endPollChain("fitAll", gen)) render();
    return;
  }
  let data;
  try {
    data = await api(`/api/files/${state.fileId}/fit-all/status?job_id=${encodeURIComponent(state.fitAllJobId)}`);
  } catch (err) {
    pollFailed("fitAll", gen, err, () => pollFitAllStatus(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    pollFailed("fitAll", gen, new Error("the server sent an empty status"),
               () => pollFitAllStatus(gen));
    return;
  }
  pollSucceeded("fitAll", gen);
  state.fitAllProgress = data.progress;
  state.fitAllTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    state.fitAll = data.result;
    state.busy = false;
    // The batch has just fitted the series on screen too, so pull its
    // result in rather than leaving the page showing a stale fit or an
    // empty step 28 under a finished run.
    adoptStoredFit(state.deSeriesKey).then(safeRender);
    safeRender();
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  if (gen === pollGen.fitAll) setTimeout(() => pollFitAllStatus(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

/**
 * Load the result the server already holds for one series, if it holds
 * one. Returns true when the screen now has a fit to draw.
 *
 * This is what turns the dropdown from a trigger into a viewer. Switching
 * series used to refit unconditionally; after a batch run that means
 * discarding a finished result and spending minutes recomputing an
 * identical one.
 */
/**
 * Open (or close) one series' fit in the dialog.
 *
 * Switching series here goes through `changeDeSeries`, the same path the
 * dropdown used, because everything derived from the old series -- the
 * tune ticks, the carry set, the tuning result -- has to be cleared or
 * the dialog shows one series' table under another's name. Closing is
 * just the open key going to null; nothing is reloaded.
 */
/** `open` on a tuned row: show that series' step 33 table. The row used to
 *  say `showing` and do nothing but change which series was loaded, because
 *  nothing on that screen rendered a tuned result. */
async function toggleTunedSeriesRow(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  if ((key || "") !== (state.deSeriesKey || "") || !state.tuneResult) {
    try {
      const qs = key ? `?series=${encodeURIComponent(key)}` : "?series=";
      const data = await api(`/api/files/${state.fileId}/tune/result${qs}`);
      state.deSeriesKey = key;
      state.tuneResult = (data && data.result) || null;
    } catch (err) {
      state.tuneResult = null;
    }
    render();
  }
}

async function toggleFitSeriesRow(key) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  if ((key || "") !== (state.deSeriesKey || "")) {
    await changeDeSeries(key);
  } else if (!state.fitResult) {
    await adoptStoredFit(key);
  }
  render();
}

async function adoptStoredFit(seriesKey) {
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "?series=";
    const data = await api(`/api/files/${state.fileId}/fit/result${qs}`);
    if (!data || !data.result) return false;
    applyFitResult(data.result);
    return true;
  } catch (err) {
    // A 404 is the ordinary answer for "this series has not been fitted
    // yet", not a failure worth showing anyone.
    if (err && err.status === 404) return false;
    throw err;
  }
}

/** The post-fit state every path needs, in one place: the result itself
 *  plus the two default tick-sets derived from it. These used to live
 *  only inside the fit poller, so any other way of obtaining a result
 *  left the TUNE and SELECT columns empty. */
function applyFitResult(result) {
  state.fitResult = result;
  const rows = result.rows || [];
  const tunableKeys = new Set(
    rows.filter((r) => r.tunable && !r.is_benchmark).map((r) => `${r.model}::${r.variant}`)
  );
  const key = result.series_key || "";
  const saved = state.tunePlan[key];
  if (saved) {
    // Ticks the user already made for THIS series. Without this, building
    // a plan across a panel is impossible: every switch reset the ticks
    // to the defaults and the previous series' choices were gone.
    // Filtered against the rows that actually exist, so a stale key from
    // an earlier fit cannot resurrect a model this fit does not have.
    state.fitSelected = new Set(saved.tune.filter((k) => tunableKeys.has(k)));
    state.fitCarry = new Set(saved.carry.filter((k) => rows.some(
      (r) => !r.failed && !r.is_benchmark && `${r.model}::${r.variant}` === k)));
  } else {
    state.fitSelected = new Set((result.pre_ticked || []).filter((k) => tunableKeys.has(k)));
    state.fitCarry = new Set(
      // An L2 ensemble that does not beat its own best member is shown but
      // not carried by default: it would only add a weaker row at step 32.
      rows.filter((r) => !r.failed && !r.is_benchmark && !r.no_gain).map((r) => `${r.model}::${r.variant}`)
    );
  }
  saveTickPlan();
}

/** Persist the current series' ticks into the cross-series plan. Called
 *  on every change, so the plan is always what the screen shows. */
function saveTickPlan() {
  const key = (state.fitResult && state.fitResult.series_key) || state.deSeriesKey || "";
  state.tunePlan[key] = {
    tune: Array.from(state.fitSelected || []),
    carry: Array.from(state.fitCarry || []),
  };
}

/** Series with at least one model ticked to score, as the batch will run
 *  them. A series ticked to tune is necessarily carried, which the
 *  backend also enforces -- a tuned config with no test score could never
 *  be promoted. */
function tunePlanEntries() {
  return Object.entries(state.tunePlan)
    .map(([key, v]) => ({
      series_key: key,
      tune: v.tune || [],
      carry: Array.from(new Set([...(v.carry || []), ...(v.tune || [])])),
    }))
    .filter((e) => e.carry.length);
}

async function pollFitStatus(gen) {
  if (!state.fitJobId || gen !== pollGen.fit) {
    if (endPollChain("fit", gen)) render();
    return;
  }
  let data;
  try {
    // ONLY the request is guarded here. Wrapping the render below in the
    // same try sent every drawing bug to `pollFailed`, which reports it
    // as "lost contact with the server" on a poll that returned 200.
    data = await api(`/api/files/${state.fileId}/fit/status?job_id=${encodeURIComponent(state.fitJobId)}`);
  } catch (err) {
    pollFailed("fit", gen, err, () => pollFitStatus(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    // Nothing readable came back, even though the request "succeeded".
    pollFailed("fit", gen, new Error("the server sent an empty status"),
               () => pollFitStatus(gen));
    return;
  }
  pollSucceeded("fit", gen);
  state.fitProgress = data.progress;
  state.fitTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    // `applyFitResult` also derives the TUNE and SELECT defaults:
    // pre_ticked is "top 2 by MASE" and can name a non-tunable model
    // (ETS never gets a checkbox), and SELECT defaults to every scorable
    // row because the test window used to score them all regardless.
    applyFitResult(data.result);
    state.busy = false;
    safeRender();
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  // Scheduled BEFORE drawing, so a drawing bug cannot stop the chain.
  if (gen === pollGen.fit) setTimeout(() => pollFitStatus(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

/**
 * TUNE and SELECT are one-way coupled, in this direction only:
 *   tuning a model necessarily carries it to the test window, because a
 *   tuned configuration with no test score can never be promoted;
 *   carrying a model says nothing about whether to spend a search on it.
 * So ticking TUNE ticks SELECT, unticking SELECT unticks TUNE, and the
 * other two transitions leave the partner alone. The server applies the
 * same implication, so this is convenience, not the enforcement.
 */
function toggleFitSelected(key) {
  if (!state.fitSelected) state.fitSelected = new Set();
  if (!state.fitCarry) state.fitCarry = new Set();
  // Ticking the Ensemble ticks its tunable members (unticking unticks
  // them): tuning an ensemble means tuning its members, then re-solving
  // the weights.
  const ensRow = key === "Ensemble::weighted"
    ? ((state.fitResult && state.fitResult.rows) || []).find((r) => r.model === "Ensemble") : null;
  const linked = ensRow ? (ensRow.tunes_members || []) : [];
  if (state.fitSelected.has(key)) {
    state.fitSelected.delete(key);
    linked.forEach((k) => state.fitSelected.delete(k));
  } else {
    state.fitSelected.add(key);
    state.fitCarry.add(key);
    linked.forEach((k) => { state.fitSelected.add(k); state.fitCarry.add(k); });
  }
  saveTickPlan();
  render();
}

function toggleFitCarry(key) {
  if (!state.fitCarry) state.fitCarry = new Set();
  if (!state.fitSelected) state.fitSelected = new Set();
  if (state.fitCarry.has(key)) {
    state.fitCarry.delete(key);
    state.fitSelected.delete(key);
  } else {
    state.fitCarry.add(key);
  }
  saveTickPlan();
  render();
}

function toggleFitFolds(key) {
  if (!state.fitExpanded) state.fitExpanded = new Set();
  if (state.fitExpanded.has(key)) state.fitExpanded.delete(key);
  else state.fitExpanded.add(key);
  render();
}

async function startTuning() {
  state.busy = true;
  state.tuneResult = null;
  state.tuneProgress = null;
  state.screen = 17;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/tune/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: state.deSeriesKey || null,
        tune: Array.from(state.fitSelected || []),
        carry: Array.from(state.fitCarry || []),
        method: state.tuneMethod, timeout_s: state.tuneTimeout }),
    });
    state.tuneJobId = data.job_id;
    pollTuneStatus(++pollGen.tune);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

/**
 * Tune and score every series the user ticked something for, in one run.
 *
 * The selection is explicit and per series rather than "everything
 * everywhere": one hyperparameter search is a whole rolling walk per
 * trial, so twenty series of them is not a button to press by accident.
 * The plan is built by switching series and ticking rows, which the
 * per-series tick state now survives.
 */
async function startTuneAll() {
  const selection = tunePlanEntries();
  // A run with no per-series plan but a pooled model in the pool is a
  // legitimate plan: the pooled model is scored on the panel either way.
  if (!selection.length && !((state.pooledConfig || {}).estimators || []).length) return;
  state.busy = true;
  state.tuneAll = null;
  state.tuneAllProgress = null;
  // Its OWN screen, the way a single-series search already gets one. This
  // ran inline on 28-30, so a search that takes half an hour happened
  // underneath three tables about something else, and its results landed
  // in the middle of them.
  state.screen = 17;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/tune-all/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        selection, method: state.tuneMethod, timeout_s: state.tuneTimeout,
        panel_method: state.panelTuneMethod, panel_timeout_s: state.panelTuneTimeout,
        panel_tune: panelSearchVariants(),
      }),
    });
    state.tuneAllJobId = data.job_id;
    pollTuneAllStatus(++pollGen.tuneAll);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

async function pollTuneAllStatus(gen) {
  if (!state.tuneAllJobId || gen !== pollGen.tuneAll) {
    if (endPollChain("tuneAll", gen)) render();
    return;
  }
  let data;
  try {
    data = await api(`/api/files/${state.fileId}/tune-all/status?job_id=${encodeURIComponent(state.tuneAllJobId)}`);
  } catch (err) {
    pollFailed("tuneAll", gen, err, () => pollTuneAllStatus(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    pollFailed("tuneAll", gen, new Error("the server sent an empty status"),
               () => pollTuneAllStatus(gen));
    return;
  }
  pollSucceeded("tuneAll", gen);
  state.tuneAllProgress = data.progress;
  state.tuneAllTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    state.tuneAll = data.result;
    state.busy = false;
    // Show the series on screen its own freshly computed table rather
    // than leaving step 31 empty under a finished run.
    adoptStoredTune(state.deSeriesKey).then(safeRender);
    safeRender();
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  if (gen === pollGen.tuneAll) setTimeout(() => pollTuneAllStatus(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

/** The step 32 table the server already holds for one series, if any. */
async function adoptStoredTune(seriesKey) {
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "?series=";
    const data = await api(`/api/files/${state.fileId}/tune/result${qs}`);
    if (!data || !data.result) return false;
    state.tuneResult = data.result;
    // Whatever this series was last ticked with, or its recommendation
    // the first time it is opened.
    const held = state.downloadSelectedBySeries[seriesKey || ""];
    state.downloadSelected = new Set(held || data.result.pre_ticked || []);
    state.forceEnabled = new Set((state.forceEnabledBySeries || {})[seriesKey || ""] || []);
    return true;
  } catch (err) {
    if (err && err.status === 404) return false;   // simply not tuned yet
    throw err;
  }
}

async function pollTuneStatus(gen) {
  if (!state.tuneJobId || gen !== pollGen.tune) {
    if (endPollChain("tune", gen)) render();
    return;
  }
  let data;
  try {
    // ONLY the request is guarded here. Wrapping the render below in the
    // same try sent every drawing bug to `pollFailed`, which reports it
    // as "lost contact with the server" on a poll that returned 200.
    data = await api(`/api/files/${state.fileId}/tune/status?job_id=${encodeURIComponent(state.tuneJobId)}`);
  } catch (err) {
    pollFailed("tune", gen, err, () => pollTuneStatus(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    // Nothing readable came back, even though the request "succeeded".
    pollFailed("tune", gen, new Error("the server sent an empty status"),
               () => pollTuneStatus(gen));
    return;
  }
  pollSucceeded("tune", gen);
  state.tuneProgress = data.progress;
  state.tuneTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    state.tuneResult = data.result;
    state.downloadSelected = new Set(data.result.pre_ticked || []);
    state.downloadSelectedBySeries[state.deSeriesKey || ""] = new Set(state.downloadSelected);
    state.forceEnabled = new Set();
    state.busy = false;
    safeRender();
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  // Scheduled BEFORE drawing, so a drawing bug cannot stop the chain.
  if (gen === pollGen.tune) setTimeout(() => pollTuneStatus(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

function toggleDownloadSelected(key) {
  if (!state.downloadSelected) state.downloadSelected = new Set();
  if (state.downloadSelected.has(key)) state.downloadSelected.delete(key);
  else state.downloadSelected.add(key);
  // Written through on every change, so walking away from this series
  // and back does not lose what was ticked.
  state.downloadSelectedBySeries[state.deSeriesKey || ""] = new Set(state.downloadSelected);
  render();
}

function forceEnableRejected(key) {
  // The spec's explicit-acknowledgement path: a rejected tuned config is
  // disabled, not absent, and an expert may override -- but the override
  // is recorded rather than silently honoured.
  if (!window.confirm(
    "This configuration was rejected by the promotion gate — it did better on the tuning folds than on held-out data, which is the signature of overfitting.\n\n" +
    "Force-enabling it is recorded in the run so anyone reading the output later can see the override was made.\n\nEnable it anyway?"
  )) return;
  if (!state.forceEnabled) state.forceEnabled = new Set();
  state.forceEnabled.add(key);
  state.forceEnabledBySeries[state.deSeriesKey || ""] = new Set(state.forceEnabled);
  toggleDownloadSelected(key);
}

async function startRefit() {
  // Step 34. Everything checked at step 33 is retrained on all available
  // history -- not only the recommended row. Refitting later is not
  // equivalent: the fold transformers are gone by then, and re-searching
  // can land on different hyperparameters than were validated.
  if (state.busy) return;
  const picks = Array.from(state.downloadSelected || []);
  if (!picks.length) {
    state.fatalError = "Nothing is checked. Tick at least one configuration to refit.";
    render();
    return;
  }
  state.busy = true;
  state.refitResult = null;
  state.refitProgress = null;
  state.bundleManifest = null;
  state.screen = 20;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/refit/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        series: state.deSeriesKey || null, picks,
        forced: Array.from(state.forceEnabled || []),
      }),
    });
    state.refitJobId = data.job_id;
    pollRefitStatus(++pollGen.refit);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

async function pollRefitStatus(gen) {
  if (!state.refitJobId || gen !== pollGen.refit) {
    if (endPollChain("refit", gen)) render();
    return;
  }
  let data;
  try {
    // ONLY the request is guarded here. Wrapping the render below in the
    // same try sent every drawing bug to `pollFailed`, which reports it
    // as "lost contact with the server" on a poll that returned 200.
    data = await api(`/api/files/${state.fileId}/refit/status?job_id=${encodeURIComponent(state.refitJobId)}`);
  } catch (err) {
    pollFailed("refit", gen, err, () => pollRefitStatus(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    // Nothing readable came back, even though the request "succeeded".
    pollFailed("refit", gen, new Error("the server sent an empty status"),
               () => pollRefitStatus(gen));
    return;
  }
  pollSucceeded("refit", gen);
  state.refitProgress = data.progress;
  state.refitTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    state.refitResult = data.result;
    state.refitExpanded = new Set();
    state.busy = false;
    safeRender();
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  // Scheduled BEFORE drawing, so a drawing bug cannot stop the chain.
  if (gen === pollGen.refit) setTimeout(() => pollRefitStatus(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

async function loadBundleManifest() {
  // Assembling every zip up front is deliberate: the screen then lists what
  // each bundle actually contains and what it weighs, instead of promising
  // a download that might fail when clicked. It is also expensive -- every
  // estimator is pickled server-side to answer -- so the answer is cached
  // per series and only recomputed when a new refit invalidates it.
  if (state.busy) return;
  // The screen marks which configurations are already saved, so it needs
  // the registry as well as the manifest.
  if (state.savedModels === null) loadSavedModels();
  if (state.bundleManifest && state.bundleManifest.series_key === (state.deSeriesKey || "")) {
    state.screen = 21;
    render();
    return;
  }
  state.busy = true;
  state.screen = 21;
  render();
  try {
    const q = state.deSeriesKey ? `?series=${encodeURIComponent(state.deSeriesKey)}` : "";
    state.bundleManifest = await api(`/api/files/${state.fileId}/bundles/manifest${q}`);
    state.bundleExpanded = new Set();
  } catch (err) {
    state.fatalError = err.message;
  }
  state.busy = false;
  render();
}

function bundleUrl(key) {
  const series = state.deSeriesKey ? `&series=${encodeURIComponent(state.deSeriesKey)}` : "";
  return `/api/files/${state.fileId}/bundle?key=${encodeURIComponent(key)}${series}`;
}

function allBundlesUrl() {
  const series = state.deSeriesKey ? `?series=${encodeURIComponent(state.deSeriesKey)}` : "";
  return `/api/files/${state.fileId}/bundles${series}`;
}

function toggleRefitExpanded(key) {
  if (!state.refitExpanded) state.refitExpanded = new Set();
  if (state.refitExpanded.has(key)) state.refitExpanded.delete(key);
  else state.refitExpanded.add(key);
  render();
}

function toggleBundleExpanded(key) {
  if (!state.bundleExpanded) state.bundleExpanded = new Set();
  if (state.bundleExpanded.has(key)) state.bundleExpanded.delete(key);
  else state.bundleExpanded.add(key);
  render();
}

/**
 * The VAL column is scored on the tuner's inner folds, not on every fold
 * step 30 used. Printed under the header because the two numbers sit two
 * screens apart under names that read as one metric, and a model that
 * collapses in an early fold looks fine here and terrible there.
 */
function valFoldLabel(t) {
  const used = t && t.val_folds, total = t && t.total_folds;
  if (!used || !total) return "validation folds";
  if (used >= total) return `all ${total} folds`;
  return `last ${used} of ${total} folds`;
}

function humanBytes(n) {
  if (n == null) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function continueFromFit() {
  state.screen = 14;
  render();
}

function colsWithRole(role) {
  return Object.keys(state.columnRoles).filter((k) => state.columnRoles[k] === role);
}

function setColumnRole(col, role) {
  if (role === "date") {
    for (const k of colsWithRole("date")) state.columnRoles[k] = "ignore";
  }
  if (role === "target") {
    for (const k of colsWithRole("target")) state.columnRoles[k] = "ignore";
  }
  state.columnRoles[col] = role;
  refreshSeries();
}

// ---------------------------------------------------------------- render
function render() {
  state.maxPos = Math.max(state.maxPos || 0, pipelinePos(state.screen));
  renderRail();
  // The landing screen is the whole page: a step rail listing 34 steps
  // nobody has started yet is not navigation, it is furniture.
  const atHome = state.screen === 0;
  document.body.classList.toggle("at-home", atHome);
  // The legacy chip strip only covers Phase A; past that the rail is the
  // navigation, so it would be a second, worse copy of the same thing.
  stepsEl.hidden = true;  // the top bar's sub-tabs replace this strip
  stepsEl.querySelectorAll(".step").forEach((el) => {
    const n = Number(el.dataset.step);
    el.classList.toggle("active", n === Math.min(state.screen, 4));
    el.classList.toggle("done", n < state.screen);
  });

  const stepInfo = stepForScreen(state.screen);
  let html = "";
  let topbar = "";
  if (atHome) {
    // no topbar: the landing screen carries its own header
  } else if (state.screen === 50 || state.screen === 51) {
    topbar += `<div class="topbar">
      <span class="eyebrow" style="margin:0">Train · ${state.screen === 50 ? "projects" : "project"}</span>
    </div>`;
  } else if (PREDICT_STEPS.some((st) => st.screen === state.screen)) {
    const st = PREDICT_STEPS.find((x) => x.screen === state.screen);
    topbar += `<div class="topbar">
      <span class="eyebrow" style="margin:0">Predict · step ${st.n} of ${PREDICT_STEPS.length} · ${esc(st.label.toLowerCase())}</span>
      <span class="spacer"></span>
      ${state.predictUpload ? `<span class="tag">${esc(state.predictUpload.filename)}</span>` : ""}
    </div>`;
  } else if (stepInfo) {
    const sibling = ALL_STEPS.filter((x) => x.screen === state.screen);
    const label = sibling.length > 1
      ? `Steps ${sibling[0].n}–${sibling[sibling.length - 1].n}`
      : `Step ${stepInfo.n}`;
    topbar += `<div class="topbar">
      <span class="eyebrow" style="margin:0">${esc(stepInfo.phase)} · ${label}</span>
      <span class="spacer"></span>
      ${projectTag()}
      ${state.filename ? `<span class="tag">${esc(state.filename)}</span>` : ""}
    </div>`;
  }
  if (state.fatalError) {
    html += `<div class="banner error" style="margin-bottom:14px">${esc(state.fatalError)}`
      + (state.pollLost ? ` <span class="pill small dark" data-action="resume-poll" style="margin-left:8px">Reconnect</span>` : "")
      + ` <span class="pill small ghost" data-action="dismiss-error" style="margin-left:8px">dismiss</span></div>`;
  }
  if (state.renderError) {
    html += `<div class="banner error" style="margin-bottom:14px">This screen failed to draw
      (${esc(state.renderError)}). That is a bug in the app, not a problem with your run or with
      the server — whatever was running is unaffected, and the browser console has the stack.
      <span class="pill small ghost" data-action="dismiss-render-error" style="margin-left:8px">dismiss</span></div>`;
  }
  if (state.pollWarning) {
    // This only shows while the server is genuinely not answering -- a 404
    // now stops at the first reply rather than being retried -- so the
    // most that can honestly be said is that the job MAY still be running.
    // It used to read "the run is still going on the server; nothing is
    // lost", which was printed verbatim over a server that had already
    // replied "Unknown file_id".
    html += `<div class="banner warn" style="margin-bottom:14px">${esc(state.pollWarning)}`
      + ` — no reply from the server. If it is just unreachable the run is still going;`
      + ` this will say so either way once it answers.</div>`;
  }
  // One loader for the whole app, drawn in place of whatever screen is
  // current. Asked for as "when selecting from the dropdown show a loader
  // until the page gets updated", and it has to be here rather than in
  // each screen: only step 28 ever had one, so switching series on the
  // profile, outlier or feature screens left the OLD series' numbers on
  // screen, under the NEW series' name, for as long as the reload took.
  // A per-screen loader is also a promise each new screen has to remember
  // to keep; this one cannot be forgotten.
  if (state.seriesSwitching !== null) {
    const wiz = document.getElementById("wizard");
    wiz.classList.toggle("wide", false);   // the loader is a narrow card
    wiz.classList.toggle("home-width", false);
    screenEl.innerHTML = topbar + html + renderSeriesSwitchLoader();
    bindEvents();
    return;
  }
  switch (state.screen) {
    case 0: html += renderHome(); break;
    case 1: html += renderScreen1(); break;
    case 2: html += renderScreen2(); break;
    case 3: html += renderScreen3(); break;
    case 4: html += renderScreen4(); break;
    case 5: html += renderScreen5(6); break;
    case 28: html += renderScreen5(7); break;
    case 29: html += renderScreen5(8); break;
    case 30: html += renderScreen5(9); break;
    case 7: html += renderScreen7(); break;
    case 8: html += renderScreen8(); break;
    case 9: html += renderScreen9(); break;
    case 10: html += renderScreen10(); break;
    case 11: html += renderScreen11(); break;
    case 12: // the old combined prepare board; its steps are screens 23-27
    case 22: // step 13's old slot, now owned by screen 11
      state.screen = 23; html += renderPrepareStep(23); break;
    case 23: case 24: case 25: case 26: case 27:
      html += renderPrepareStep(state.screen); break;
    case 13: html += renderScreen13(); break;
    case 14: html += renderScreen14(); break;
    case 15: html += renderScreen15(); break;
    case 31: html += renderLayersScreen(); break;
    case 16: html += renderScreen16(); break;
    case 17: html += renderScreen17(); break;
    case 18: html += renderScreen18(); break;
    // 19 was step 33, now folded into 18. Routed there so a stale link
    // or a browser back lands on the merged screen rather than nothing.
    case 19: state.screen = 18; html += renderScreen18(); break;
    case 20: html += renderScreen20(); break;
    case 21: html += renderScreen21(); break;
    case 40: html += renderPredictModels(); break;
    case 50: html += renderProjects(); break;
    case 51: html += renderProject(); break;
    case 41: html += renderPredictData(); break;
    case 42: html += renderPredictRun(); break;
    case 43: html += renderPlan(); break;
    case 44: html += renderStaffing(); break;
  }
  // Screens built on pageHead() carry their own eyebrow; the rest keep the
  // old one-line bar above them.
  if (!html.includes('class="page-head"')) html = topbar + html;
  // The step 30-33 tables carry up to 13 columns; the wizard's usual
  // 560px column can't show them without horizontal scrolling, which
  // would hide the trailing controls off the right edge.
  const wideScreen = (state.screen === 16 && !!state.fitResult)
    || (state.screen === 17 && !!state.tuneResult)
    || ((state.screen === 18 || state.screen === 19) && !!state.tuneResult)
    || (state.screen === 20 && !!state.refitResult)
    || (state.screen === 21 && !!state.bundleManifest)
    || PREDICT_STEPS.some((st) => st.screen === state.screen);
  const wizardEl = document.getElementById("wizard");
  wizardEl.classList.toggle("wide", wideScreen);
  wizardEl.classList.toggle("home-width", atHome);
  screenEl.innerHTML = html;
  // Lock the page behind an open dialog. The scrim is fixed and covers
  // everything, but a wheel over it still scrolls the body underneath,
  // so the blurred page slides about behind a dialog that does not move.
  document.body.classList.toggle("modal-open", !!screenEl.querySelector(".modal-scrim"));
  bindEvents();
  scheduleRunSave();
}

function renderScreen1() {
  const body = !state.fileId
    ? `
    <div class="dropzone" id="dropzone">
      drag file here &nbsp;·&nbsp; or <u>browse</u>
      <div class="hint">csv · tsv · xls · xlsx · json · parquet</div>
    </div>
    <input type="file" id="fileInput" style="display:none" accept=".csv,.tsv,.txt,.xls,.xlsx,.json,.parquet">
    ${state.busy ? '<div class="spinner-line">reading file…</div>' : ""}
  `
    : `
    <div class="file-box">
      <div class="row">
        <span class="file-name">${esc(state.filename)}</span>
        <span class="file-size">${esc(state.sizeLabel)}</span>
      </div>
      ${state.format ? `<div class="sig-row">
        <span class="sig-chip">${esc(state.format.signature_hex)}</span>
        <span class="sig-arrow">→ read as ${esc(state.format.label.toLowerCase())}</span>
      </div>
      ${state.format.warnings.map((w) => `<div class="banner warn">${esc(w)}</div>`).join("")}` : ""}
      <div class="pill-row">
        <label class="pill" style="position:relative">
          Override format ▾
          <select id="formatOverride" data-action="setting" style="position:absolute;inset:0;opacity:0;cursor:pointer">
            ${FORMAT_OPTIONS.map((o) => `<option value="${o.value}" ${o.value === state.settings.format ? "selected" : ""}>${o.label}</option>`).join("")}
          </select>
        </label>
        <span class="pill ghost" data-action="replace-file">Replace file</span>
      </div>
    </div>
  `;

  const project = state.projectId
    ? `<div class="note-box">Into project <b>${esc(state.runProjectName || "")}</b> — saved after every step, resumable from the project.</div>`
    : `<div class="note-box warn">Not in a project: this run lives only in the server's memory and is lost when it stops.
         <div style="margin-top:8px"><span class="pill small" data-action="goto-projects">Pick a project</span></div></div>`;
  const side = panel("What you can upload", `
      <ul class="checks">
        ${checkItem("done", "csv · tsv · txt", "any delimiter and encoding — detected, then confirmed")}
        ${checkItem("done", "xls · xlsx", "pick the sheet on the next screen")}
        ${checkItem("done", "json · parquet", "records or columns")}
        ${checkItem("todo", "Minimum", "one date column and one numeric target; group keys and regressors are optional")}
      </ul>`) + project;
  return `
    ${pageHead({ title: "Drop your history file", lede: "Upload the history you want to forecast. The format is read from the file's own bytes, not its name." })}
    ${withSide(panel(state.fileId ? "File" : "", body), side)}
    ${pageFoot(
      state.projectId && state.project
        ? `<button class="pill ghost" data-action="project-open" data-id="${esc(state.projectId)}">← Project</button>`
        : `<button class="pill ghost" data-action="go-home">← Start</button>`,
      `<button class="pill dark" data-action="next-1" ${state.fileId ? "" : "disabled"}>Next: parse →</button>`)}
  `;
}

function renderScreen2() {
  const fmt = state.settings.format;
  const isDelimited = fmt === "delimited";
  const isExcel = fmt === "xlsx" || fmt === "xls";
  const isJson = fmt === "json";
  const isParquet = fmt === "parquet";

  let settingsBlock = "";
  if (isDelimited) {
    settingsBlock = `
      <div class="grid3">
        <div class="field">
          <label>ENCODING</label>
          <select id="setEncoding" data-action="setting">
            ${ENCODING_OPTIONS.map((e) => `<option value="${e}" ${e === state.settings.encoding ? "selected" : ""}>${e}</option>`).join("")}
          </select>
          <span class="sub">${state.encodingGuess ? `conf. ${state.encodingGuess.confidence}` : ""}</span>
        </div>
        <div class="field">
          <label>DELIMITER</label>
          <select id="setDelimiter" data-action="setting">
            ${DELIMITER_OPTIONS.map((d) => `<option value="${d.value === "\t" ? "\\t" : d.value}" ${d.value === state.settings.delimiter ? "selected" : ""}>${d.label}</option>`).join("")}
          </select>
          <span class="sub">${state.delimiterGuess ? state.delimiterGuess.method : ""}${state.delimiterGuess && state.delimiterGuess.ambiguous_with ? " · unclear, also tried " + esc(state.delimiterGuess.ambiguous_with) : ""}</span>
        </div>
        <div class="field">
          <label>HEADER ROW</label>
          <div class="stepper">
            <button type="button" data-action="header-dec">−</button>
            <span>${state.settings.header_row + 1}</span>
            <button type="button" data-action="header-inc">+</button>
          </div>
          <span class="sub">${state.settings.header_row} junk row${state.settings.header_row === 1 ? "" : "s"}</span>
        </div>
      </div>
    `;
  } else if (isExcel) {
    settingsBlock = `
      <div class="grid3">
        <div class="field">
          <label>READER</label>
          <select disabled><option>${fmt === "xlsx" ? "read_excel" : "read_excel (xls)"}</option></select>
        </div>
        <div class="field">
          <label>SHEET</label>
          <select id="setSheet" data-action="setting">
            ${state.sheetNames.map((s) => `<option value="${esc(s)}" ${s === state.settings.sheet_name ? "selected" : ""}>${esc(s)} (${fmtNum(state.sheetRowCounts[s] ?? 0)})</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label>HEADER ROW</label>
          <div class="stepper">
            <button type="button" data-action="header-dec">−</button>
            <span>${state.settings.header_row + 1}</span>
            <button type="button" data-action="header-inc">+</button>
          </div>
          <span class="sub">${state.settings.header_row} junk row${state.settings.header_row === 1 ? "" : "s"}</span>
        </div>
      </div>
    `;
  } else if (isJson) {
    settingsBlock = `
      <div class="grid3">
        <div class="field">
          <label>ENCODING</label>
          <select id="setEncoding" data-action="setting">
            ${ENCODING_OPTIONS.map((e) => `<option value="${e}" ${e === state.settings.encoding ? "selected" : ""}>${e}</option>`).join("")}
          </select>
        </div>
        <div class="field"><label>READER</label><select disabled><option>json_normalize</option></select></div>
        <div class="field"><label>HEADER ROW</label><span class="sub">n/a — structured format</span></div>
      </div>
    `;
  } else if (isParquet) {
    settingsBlock = `<div class="subtle">Parquet is columnar and self-describing — no encoding, delimiter or header row to set.</div>`;
  }

  const previewMaxCols = Math.max(1, ...state.rawPreview.map((r) => r.length));
  const rawPreviewBlock =
    isParquet || !state.rawPreview.length
      ? ""
      : `
      <div class="preview-panel">
        <div class="preview-head">${isJson ? "RAW PREVIEW" : "RAW PREVIEW — click a row to set the header"}</div>
        <div class="preview-table" style="overflow-x:auto">
          ${state.rawPreview
            .map((cells, i) => {
              const isHeader = !isJson && i === state.settings.header_row;
              const padded = Array.from({ length: previewMaxCols }, (_, ci) => (cells[ci] ?? ""));
              const rowCells = padded.map((c) => `<span class="preview-cell">${esc(c) || "&nbsp;"}</span>`).join("");
              return `<div class="preview-row-grid ${isHeader ? "header" : "data"}" style="grid-template-columns:repeat(${previewMaxCols},minmax(72px,1fr))" ${isJson ? "" : `data-action="set-header" data-row="${i}"`}>${rowCells}</div>`;
            })
            .join("")}
        </div>
      </div>
    `;

  const errorBlock = state.parseError ? `<div class="banner error"><div class="banner-title">Couldn't read this file</div>${esc(state.parseError)}</div>` : "";

  return `
    ${pageHead({ title: "Parse settings", lede: "Detected from the file — change any of them and the preview follows.",
                 actions: `<span class="tag">auto-detected · edit any</span>` })}
    ${errorBlock}
    ${panel("How to read it", settingsBlock || `<span class="sub">Nothing to set for this format.</span>`)}
    ${rawPreviewBlock ? panel("", rawPreviewBlock, { cls: "panel-preview" }) : ""}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-1">← Back</button>`,
      `<button class="pill dark" data-action="read-file" ${state.busy ? "disabled" : ""}>${state.busy ? "Reading…" : "Read file →"}</button>`)}
  `;
}

function renderScreen3() {
  if (!state.gate) return `<div class="card"><span class="spinner-line">checking…</span></div>`;
  const g = state.gate;
  const items = g.checks
    .map((c) => `<span class="${c.passed ? "" : "fail"}">${c.passed ? "✓" : "✗"} ${esc(c.label)}</span>`)
    .join(" &nbsp;·&nbsp; ");

  const freqNote =
    state.frequency && state.frequency.label && state.frequency.label !== "unknown"
      ? `<span class="sub">detected ${esc(state.frequency.label)} cadence${state.frequency.has_time ? " (has time-of-day)" : ""} → m=${state.frequency.suggested_seasonal_period} by default</span>`
      : "";

  const mControl = `
    <div class="m-field">
      seasonal period m =
      <input type="number" id="seasonalPeriod" data-action="setting" min="1" value="${state.seasonalPeriod}">
      <span>observations per cycle, not months: 12 for monthly data (a year),
            4 for quarterly (a year), 7 for daily (a week), 24 for hourly (a day)</span>
    </div>
    ${freqNote}
  `;

  const rejectBlock = !g.passed
    ? `
    <div class="banner error">
      <div class="banner-title">Can't use this file yet</div>
      <div>${esc(g.message)}</div>
      <div class="pill-row" style="margin-top:8px">
        <span class="pill small on-red" data-action="back-to-2">Back to parse</span>
        <span class="pill small on-red" data-action="pick-another">Pick another file</span>
      </div>
    </div>
  `
    : "";

  const checks = `<ul class="checks">${g.checks.map((c) => checkItem(c.passed ? "done" : "bad", esc(c.label))).join("")}</ul>
      <div class="sub" style="margin-top:12px">floor = max(10, 2 × ${g.seasonal_period}) = ${g.floor}</div>`;
  return `
    ${pageHead({ title: "Size & emptiness check", lede: "Enough rows to learn a full seasonal cycle twice, and nothing empty that would stop the run later." })}
    ${rejectBlock}
    ${kpiStrip([
      { label: "Rows", value: fmtNum(g.rows) },
      { label: "Columns", value: fmtNum(g.cols) },
      { label: "Floor (2m)", value: fmtNum(g.floor), sub: "fewest rows a series needs" },
      { label: "Checks", value: `${g.checks.filter((c) => c.passed).length} / ${g.checks.length}`, tone: g.passed ? "good" : "bad", sub: g.passed ? "all passed" : "fix before continuing" },
    ])}
    ${withSide(panel("Seasonal period", mControl), panel("Checks", checks))}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-2">← Back</button>`,
      `<button class="pill dark" data-action="next-3" ${g.passed ? "" : "disabled"}>Next: roles →</button>`)}
  `;
}

function renderScreen4() {
  if (!state.roles) return `<div class="card"><span class="spinner-line">looking at columns…</span></div>`;
  const suggestedCount = state.roles.columns.filter((c) => c.suggested_role !== "ignore").length;

  const rows = state.roles.columns
    .map((c) => {
      const role = state.columnRoles[c.name] || "ignore";
      const sampleExtra = c.kind === "string" && role === "group" ? ` (${fmtNum(c.nunique)} uniq)` : "";
      // A column with a time-of-day component (e.g. "1980-01-01T00:00") is a
      // datetime, not just a calendar date — label the Date option for it
      // accordingly. The role id itself stays "date": it's still the one
      // time-index column, just labeled by what it actually contains.
      const dateLabel = c.has_time ? "Datetime" : "Date";
      const options = ROLE_OPTIONS.map((o) => (o.value === "date" ? { ...o, label: dateLabel } : o));
      const confidence =
        role === "date" && c.confidence != null
          ? `<span class="confidence">${c.confidence}%${c.frequency_label && c.frequency_label !== "unknown" ? " · " + esc(c.frequency_label) : ""}</span>`
          : "";
      return `
        <tr>
          <td>${esc(c.name)}</td>
          <td class="sample">${esc(c.sample)}${esc(sampleExtra)}</td>
          <td>
            <select class="role-select role-${role}" data-action="set-role" data-col="${esc(c.name)}">
              ${options.map((o) => `<option value="${o.value}" ${o.value === role ? "selected" : ""}>${o.label}</option>`).join("")}
            </select>
            ${confidence}
          </td>
        </tr>
      `;
    })
    .join("");

  const s = state.seriesStats;
  const groupKeys = colsWithRole("group");
  let summary;
  if (!s) {
    summary = "";
  } else if (groupKeys.length) {
    summary = `${groupKeys.map(esc).join(" × ")} → <b>${fmtNum(s.n_series)} series</b>, ${fmtNum(s.total_rows)} rows. Longest ${fmtNum(s.longest)} pts, shortest ${fmtNum(s.shortest)}.`;
  } else {
    summary = `No grouping keys → <b>1 series</b>, ${fmtNum(s.total_rows)} rows.`;
  }
  const belowFloor = s && s.below_floor > 0 ? `<span class="warn-note">${fmtNum(s.below_floor)} series shorter than the size-gate floor (${fmtNum(s.floor)} pts) — they'll be dropped or flagged downstream.</span>` : "";

  const roleOf = (r) => colsWithRole(r);
  const dateCols = roleOf("date"), targetCols = roleOf("target");
  const side = panel("Ready to continue?", `<ul class="checks">
      ${checkItem(dateCols.length ? "done" : "bad", "Date column", dateCols.length ? esc(dateCols.join(", ")) : "pick one column as the date")}
      ${checkItem(targetCols.length ? "done" : "bad", "Target column", targetCols.length ? esc(targetCols.join(", ")) : "pick the number to forecast")}
      ${checkItem("done", "Series", s ? (groupKeys.length ? `${fmtNum(s.n_series)} series by ${groupKeys.map(esc).join(" × ")}` : "1 series — no group keys") : "—")}
      ${s && s.below_floor > 0 ? checkItem("warn", "Short series", `${fmtNum(s.below_floor)} below the ${fmtNum(s.floor)}-point floor`) : ""}
    </ul>`) + (s ? `<div class="note-box">${summary}</div>` : "");
  return `
    ${pageHead({ title: "Tell us what each column is", lede: "Roles are guessed from names and values. Change any that look wrong — only the date and the target are required.",
                 actions: `<span class="tag">${suggestedCount} of ${state.roles.columns.length} suggested</span>` })}
    ${withSide(panel(`Columns · ${state.filename || ""}`, `<div class="tw"><table class="roles">
        <thead><tr><th>Column</th><th>Sample</th><th>Role</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>${belowFloor ? `<div class="series-summary panel-pad">${belowFloor}</div>` : ""}`, { flush: true }), side)}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-3">← Back</button>`,
      `<button class="pill dark" data-action="confirm" ${state.busy ? "disabled" : ""}>${state.busy ? "Confirming…" : "Confirm & continue →"}</button>`)}
  `;
}

// Shared run-level breadcrumb (A ingest / B clean / C profile / D model) —
// shown at the top of every Phase B/C/D screen so B and C read as tabs of
// one run, not separate tools (per design 2c's own framing).
const PHASE_STAGES = [
  { id: "A", label: "ingest" },
  { id: "B", label: "clean" },
  { id: "C", label: "profile" },
  { id: "D", label: "split" },
  { id: "E", label: "prepare" },
  { id: "E2", label: "eligibility" },
  { id: "F", label: "features" },
  { id: "G", label: "validate" },
];

const PROVENANCE_LABELS = {
  structural_zero: "Structural zero — fill 0",
  recording_outage: "Recording outage — keep NaN",
  ambiguous: "Ambiguous — keep NaN (default)",
};
function phaseBreadcrumb(activeId) {
  return "";  // the top bar's phase stepper replaces this crumb
  // eslint-disable-next-line no-unreachable
  const activeIdx = PHASE_STAGES.findIndex((s) => s.id === activeId);
  return `
    <div class="phase-crumb">
      ${PHASE_STAGES.map((s, i) => {
        const cls = i < activeIdx ? "crumb done" : i === activeIdx ? "crumb active" : "crumb future";
        return `<span class="${cls}">${s.id} · ${s.label}</span>`;
      }).join("")}
    </div>
  `;
}

function renderScreen5(only) {
  const r = state.cleaningReport;
  if (!r) return `<div class="card"><span class="spinner-line">looking at the confirmed data…</span></div>`;
  const c = state.confirmed;

  // --- 6. dtypes -------------------------------------------------
  // Every confirmed column gets a row with an editable kind dropdown — not
  // just the ones that needed a decision — so a wrong auto-detection on
  // any column can be corrected directly here.
  const needsYouEntries = r.coercion.entries.filter((e) => e.blocking && !e.resolved);
  const autoAppliedCount = r.coercion.entries.filter((e) => !e.is_override).length;
  const kindOptions = r.coercion.kind_options || KIND_OPTIONS_FALLBACK;

  const dtypeRows = r.coercion.entries
    .map((e) => {
      const currentDecision = state.cleanDecisions.dtype_decisions[e.column];
      const selectValue = currentDecision || "auto";
      const flagged = e.blocking && !e.resolved;
      const detected = `${esc(e.after_dtype)}${e.failed ? ` · ${fmtNum(e.failed)}/${fmtNum(e.attempted)} failed (${e.failed_pct}%)` : ""}`;
      const defaultKind = DEFAULT_KIND_BY_ROLE[e.role] || "text";
      return `
        <tr class="${flagged ? "flagged-row" : ""}">
          <td>${esc(e.column)}</td>
          <td class="mono-note">${esc(e.role)}</td>
          <td class="mono-note">${detected}</td>
          <td>
            <select class="dtype-kind-select ${flagged ? "flagged" : ""}" data-action="dtype-kind" data-col="${esc(e.column)}">
              <option value="auto" ${selectValue === "auto" ? "selected" : ""}>Auto (${esc(KIND_LABELS[defaultKind] || defaultKind)})</option>
              ${kindOptions.map((k) => `<option value="${k}" ${selectValue === k ? "selected" : ""}>${esc(KIND_LABELS[k] || k)}</option>`).join("")}
            </select>
          </td>
        </tr>
      `;
    })
    .join("");

  // --- 7. duplicates -----------------------------------------------
  const dup = r.duplicates;
  const aggRows = Object.entries(dup.agg_plan)
    .map(
      ([col, fn]) => `
      <div class="agg-row">
        <span>${esc(col)}</span>
        <select class="agg-select" data-action="agg-override" data-col="${esc(col)}">
          ${["sum", "mean", "max", "min", "first", "last"].map((f) => `<option value="${f}" ${f === fn ? "selected" : ""}>${f} ▾</option>`).join("")}
        </select>
      </div>`
    )
    .join("");

  // --- 8. sort/index/frequency -------------------------------------
  const freq = r.frequency;
  const freqAliasOptions = ["h", "D", "W-MON", "MS", "QS", "AS"];
  const bars = freq.recent_bars
    .map((present) => `<div class="freq-bar ${present ? "present" : "gap"}"></div>`)
    .join("");

  // --- 9. truncate ---------------------------------------------------
  const trunc = r.truncate;
  const truncateOn = state.cleanDecisions.truncate;

  const outstandingLine =
    r.outstanding > 0
      ? `${r.outstanding} decision${r.outstanding === 1 ? "" : "s"} outstanding`
      : "all decisions resolved";

  // Steps 6-9 are one screen each. The prelude above still computes all
  // four, because the footer counts decisions outstanding across the whole
  // phase and Apply stays disabled until every one of them is resolved,
  // wherever you happen to be standing.
  const freqLine = freq.is_irregular
    ? "Irregular spacing — asfreq skipped. This series routes to the irregular-frequency branch (Prophet) later."
    : `asfreq → ${fmtNum(freq.missing_periods)} missing period${freq.missing_periods === 1 ? "" : "s"} now explicit NaN. Profile decides how to fill them.`;
  const truncLine = trunc.applied
    ? `Today is ${esc(trunc.today)} — the latest period is ${trunc.elapsed_pct}% elapsed and still accumulating. Last usable period: <b>${esc(trunc.last_usable_period)}</b>.`
    : trunc.reason === "truncation turned off"
      ? `Truncation off — today's ${trunc.elapsed_pct}%-elapsed final period is kept as-is, still accumulating.`
      : trunc.last_usable_period
        ? `Today is ${esc(trunc.today)} — the last period (${esc(trunc.last_usable_period)} onward) is already complete. Nothing to truncate.`
        : esc(trunc.reason || "Nothing to truncate.");
  const PAGES = {
    6: {
      lede: "Each confirmed column's kind, detected from its values. Change any that look wrong; a column that failed to convert needs a decision.",
      kpis: [
        { label: "Columns", value: fmtNum(r.coercion.entries.length) },
        { label: "Converted automatically", value: `${autoAppliedCount} / ${r.coercion.entries.length}` },
        { label: "Need a decision", value: fmtNum(needsYouEntries.length), tone: needsYouEntries.length ? "warn" : "good" },
        { label: "Dropped", value: fmtNum(r.coercion.dropped_columns.length) },
      ],
      main: panel("Columns", `<div class="tw"><table class="dtype-table">
            <thead><tr><th>Column</th><th>Role</th><th>Detected</th><th>Kind — edit if wrong</th></tr></thead>
            <tbody>${dtypeRows}</tbody>
          </table></div>`, { flush: true, extra: `<span class="tag">${autoAppliedCount} of ${r.coercion.entries.length} auto</span>` }),
    },
    7: {
      lede: "Identical rows are dropped. Rows that share a date but differ are transactions — they are aggregated, not dropped.",
      kpis: [
        { label: "Identical rows dropped", value: fmtNum(dup.identical_dropped), sub: "kept the first" },
        { label: "Same date, different values", value: dup.had_group_duplicates ? `${fmtNum(dup.rows_before_agg)} → ${fmtNum(dup.rows_after_agg)}` : "none", sub: dup.had_group_duplicates ? "rows, after aggregating" : "nothing to aggregate" },
      ],
      main: dup.had_group_duplicates
        ? panel("Aggregate by", `<div class="agg-table"><div class="agg-head"><span>Column</span><span>Aggregate by</span></div>${aggRows}</div>
            <div class="sub" style="margin-top:10px">grouped by ${["date", ...dup.group_keys].map(esc).join(" + ")}</div>`)
        : panel("", `<div class="note-box">No rows share a date within a series — nothing to aggregate.</div>`),
    },
    8: {
      lede: "Rows are sorted by date and put on a regular calendar. Missing periods become explicit gaps for Profile to decide on.",
      actions: `<label class="pill ghost small" style="position:relative">
            Override frequency ▾
            <select data-action="freq-override" aria-label="Override frequency" style="position:absolute;inset:0;opacity:0;cursor:pointer">
              <option value="">auto</option>
              ${freqAliasOptions.map((a) => `<option value="${a}" ${a === state.cleanDecisions.freq_override ? "selected" : ""}>${a}</option>`).join("")}
            </select>
          </label>`,
      kpis: [
        { label: "Detected frequency", value: freq.is_irregular ? "Irregular" : freq.label, sub: freq.is_irregular ? "no single gap size" : `${esc(freq.alias)} · ${Math.round(freq.agreement * 100)}% of gaps agree` },
        { label: "Missing periods", value: freq.is_irregular ? "—" : fmtNum(freq.missing_periods), sub: "now explicit gaps", tone: freq.missing_periods ? "warn" : "" },
        freq.oversized_groups_skipped ? { label: "Series skipped", value: fmtNum(freq.oversized_groups_skipped), tone: "warn", sub: "date range too wide" } : null,
      ],
      main: panel("Recent periods", `${freq.recent_bars.length ? `<div class="freq-bars">${bars}</div>` : ""}
          <div class="dv-line" style="margin-top:12px">${freqLine}</div>
          ${freq.oversized_groups_skipped ? `<div class="note-box warn" style="margin-top:12px">${fmtNum(freq.oversized_groups_skipped)} series skipped asfreq — their date range was too wide to be a real calendar span (likely a bad date value). Left sorted, gaps not filled.</div>` : ""}`,
        { extra: `<span>mode of diff() · <span class="pill chip blue">${freq.is_irregular ? "irregular" : `${esc(freq.alias)} · ${esc(freq.label)}`}</span></span>` }),
    },
    9: {
      lede: "A final period that has not finished yet looks like a sudden drop. Truncating it keeps the models from learning that drop.",
      kpis: [
        { label: "Rows", value: `${fmtNum(trunc.rows_before)} → ${fmtNum(trunc.rows_after)}` },
        { label: "Series", value: trunc.series_before === trunc.series_after ? fmtNum(trunc.series_before) : `${fmtNum(trunc.series_before)} → ${fmtNum(trunc.series_after)}` },
        trunc.elapsed_pct != null ? { label: "Final period elapsed", value: `${trunc.elapsed_pct}%` } : null,
      ],
      main: panel("Incomplete final period", `<div class="dv-line">${truncLine}</div>`,
        { extra: `<span class="toggle-row" data-action="toggle-truncate" role="switch" aria-checked="${truncateOn}">
            <span class="toggle-switch ${truncateOn ? "on" : ""}"><span class="knob"></span></span>Truncate</span>` }),
    },
  };

  const order = [6, 7, 8, 9];
  const n = order.includes(only) ? only : 6;
  const i = order.indexOf(n);
  const prevScreen = i > 0 ? CLEAN_SCREEN[order[i - 1]] : null;
  const nextStep = i < order.length - 1 ? order[i + 1] : null;
  const pg = PAGES[n];
  const side = panel("Cleaning steps", `<ul class="checks">
      ${order.map((k, j) => checkItem(j < i ? "done" : j === i ? "current" : "todo", esc(CLEAN_TITLES[k]),
        k === 6 && needsYouEntries.length ? `${needsYouEntries.length} need a decision` : "", j < i ? "✓" : String(k))).join("")}
    </ul>`) + `<div class="note-box">Structural cleaning learns nothing from the data, so it runs on the whole file before any split.</div>`;

  return `
    ${pageHead({ title: CLEAN_TITLES[n], lede: pg.lede, actions: pg.actions || "" })}
    ${kpiStrip(pg.kpis || [])}
    ${withSide(pg.main, side)}
    ${pageFoot(prevScreen
        ? `<button class="pill ghost" data-action="goto-step" data-screen="${prevScreen}">← Back</button>`
        : `<button class="pill ghost" data-action="back-to-4">← Back</button>`,
      nextStep
        ? `<button class="pill dark" data-action="goto-step" data-screen="${CLEAN_SCREEN[nextStep]}">Next: ${esc(CLEAN_TITLES[nextStep].toLowerCase())} →</button>`
        : `<button class="pill dark" data-action="apply-cleaning" ${r.outstanding > 0 || state.busy ? "disabled" : ""}>${state.busy ? "Applying…" : "Apply cleaning →"}</button>`,
      esc(outstandingLine))}
  `;
}


// ---- Phase C screens (design 3a: target plot first, then a column list you drill into) ----
function fmtNum2(v) {
  if (v === null || v === undefined) return "—";
  return Number(v).toLocaleString(undefined, { maximumFractionDigits: 2 });
}

// Math.min(...arr)/Math.max(...arr) spread every element as a function
// argument — fine for small arrays, but it throws "Maximum call stack size
// exceeded" once an array gets into the tens of thousands (a real crash
// seen on a several-hundred-thousand-row single-series file). A plain loop
// has no such limit.
function arrayMin(arr) {
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] < m) m = arr[i];
  return m;
}
function arrayMax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

// ============================================================== chart kit
// A small set of primitives shared by every plot, so the charts read as one
// system instead of four hand-rolled SVGs.
//
// Three things the old plots got wrong and this fixes:
//   * `preserveAspectRatio="none"` stretched the viewBox to the container,
//     which scales the STROKE too -- a 1.8px line came out thick
//     horizontally and thin vertically, and circles came out as ellipses.
//     Everything here renders at its true aspect with an explicit height.
//   * No axes, ticks or gridlines at all, so no value could be read off a
//     plot; the numbers had to be looked up in the table beside it.
//   * Hardcoded hexes that ignored the theme. Marks use the palette
//     tokens, so light and dark both work and the charts match the chrome.
const CHART_PAD = { t: 10, r: 14, b: 22, l: 46 };

/** Round tick steps: 1, 2, 2.5, 5, 10 x 10^n. */
function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { lo: 0, hi: 1, ticks: [0, 1] };
  if (min === max) { const pad = Math.abs(min) || 1; min -= pad * 0.5; max += pad * 0.5; }
  const raw = (max - min) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(Number(v.toFixed(10)));
  return { lo, hi, ticks };
}

function axisNum(v) {
  const a = Math.abs(v);
  if (a >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (a >= 1e4) return `${Math.round(v / 1e3)}k`;
  if (a >= 100) return String(Math.round(v));
  if (a >= 1) return String(Number(v.toFixed(1)));
  return String(Number(v.toFixed(3)));
}

/** Day-level labels, for a chart whose whole x range is a few days. */
function dayDate(d) {
  const t = new Date(d);
  if (Number.isNaN(t.getTime())) return String(d).slice(0, 10);
  return t.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function shortDate(d) {
  const t = new Date(d);
  if (Number.isNaN(t.getTime())) return String(d).slice(0, 10);
  return t.toLocaleDateString(undefined, { month: "short", year: "2-digit" });
}

/**
 * One line chart.
 *   series : [{ points:[[x,y]|null], color, label, width }]  (x in 0..n-1)
 *   bands  : [{ x0, x1, kind }]      status shading behind the data
 *   marks  : [{ x, y, kind, label }] point annotations
 *   rules  : [{ x, label }]          dashed vertical rules
 * `labels` are the x-axis category labels (dates); ticks are sampled from them.
 */
function lineChart({ series, labels, bands = [], marks = [], rules = [], height = 190,
                     yTitle = "", xFormat = shortDate, hover = false,
                     id = "c" + Math.random().toString(36).slice(2, 8) }) {
  const W = 760, H = height;
  const pad = CHART_PAD;
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const n = Math.max(1, labels.length);

  const all = [];
  series.forEach((s) => s.points.forEach((p) => { if (p && Number.isFinite(p[1])) all.push(p[1]); }));
  // A band drawn outside the axis range would be clipped into a lie about
  // how wide the interval is, so it sets the scale too.
  series.forEach((s) => (s.band || []).forEach((p) => {
    if (p && Number.isFinite(p[1])) all.push(p[1]);
    if (p && Number.isFinite(p[2])) all.push(p[2]);
  }));
  marks.forEach((m) => { if (Number.isFinite(m.y)) all.push(m.y); });
  const { lo, hi, ticks } = niceTicks(arrayMin(all), arrayMax(all), 4);
  const span = hi - lo || 1;

  const X = (i) => pad.l + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
  const Y = (v) => pad.t + ih - ((v - lo) / span) * ih;

  const grid = ticks.map((v) =>
    `<line class="grid-line" x1="${pad.l}" y1="${Y(v).toFixed(1)}" x2="${W - pad.r}" y2="${Y(v).toFixed(1)}"/>`
    + `<text class="tick-label" x="${pad.l - 7}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${axisNum(v)}</text>`
  ).join("");

  const xIdx = n <= 1 ? [0] : [0, Math.round((n - 1) / 2), n - 1];
  const xTicks = [...new Set(xIdx)].map((i) =>
    `<text class="tick-label" x="${X(i).toFixed(1)}" y="${H - 6}" text-anchor="${i === 0 ? "start" : i === n - 1 ? "end" : "middle"}">${esc(xFormat(labels[i]))}</text>`
  ).join("");

  const bandFill = { outage: "var(--critical)", test: "var(--series-2)", val: "var(--series-3)", train: "var(--series-1)" };
  const bandSvg = bands.map((b) => {
    const x0 = X(Math.max(0, b.x0)), x1 = X(Math.min(n - 1, b.x1));
    return `<rect x="${x0.toFixed(1)}" y="${pad.t}" width="${Math.max(1.5, x1 - x0).toFixed(1)}" height="${ih}"
                  fill="${bandFill[b.kind] || "var(--ink-muted)"}" opacity=".10"/>`;
  }).join("");

  const ruleSvg = rules.map((r) =>
    `<line class="crosshair" x1="${X(r.x).toFixed(1)}" y1="${pad.t}" x2="${X(r.x).toFixed(1)}" y2="${pad.t + ih}"/>`
  ).join("");

  const lines = series.map((s) => {
    const segs = [];
    let cur = [];
    s.points.forEach((p) => {
      if (!p || !Number.isFinite(p[1])) { if (cur.length > 1) segs.push(cur); cur = []; }
      else cur.push(`${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`);
    });
    if (cur.length > 1) segs.push(cur);
    if (!segs.length && s.points.some((p) => p && Number.isFinite(p[1]))) {
      // A single surviving point draws nothing as a polyline; show the dot.
      const p = s.points.find((q) => q && Number.isFinite(q[1]));
      return `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="3" fill="${s.color}"/>`;
    }
    return segs.map((seg) =>
      `<polyline class="series-line" points="${seg.join(" ")}" stroke="${s.color}" stroke-width="${s.width || 2}"/>`
    ).join("");
  }).join("");

  const areaSvg = series.filter((s) => s.band).map((s) => {
    const up = [], dn = [];
    s.band.forEach((p) => {
      if (!p || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) return;
      up.push(`${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`);
      dn.unshift(`${X(p[0]).toFixed(1)},${Y(p[2]).toFixed(1)}`);
    });
    if (up.length < 2) return "";
    return `<polygon class="series-band" points="${up.concat(dn).join(" ")}" fill="${s.color}"/>`;
  }).join("");

  // Status marks carry a shape as well as a colour, never colour alone.
  const markSvg = marks.map((m) => {
    const cx = X(m.x), cy = Y(m.y);
    const col = m.kind === "outlier" ? "var(--warning)" : "var(--critical)";
    return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="none" stroke="${col}" stroke-width="2"/>`
         + `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="1.5" fill="${col}"/>`;
  }).join("");

  // The hover layer carries the geometry and the plotted values into the
  // DOM, so the readout reads what was drawn instead of recomputing a
  // second, possibly different, version of it. Values are dense per label
  // index (null where a series does not reach), which keeps the lookup a
  // single array index on every pointer move.
  const hoverData = hover ? {
    padL: pad.l, iw, padT: pad.t, ih, n,
    labels,
    series: series.map((sr) => {
      const dense = new Array(n).fill(null);
      sr.points.forEach((pt) => {
        if (pt && Number.isFinite(pt[1]) && pt[0] >= 0 && pt[0] < n) dense[Math.round(pt[0])] = pt[1];
      });
      const bandDense = sr.band ? new Array(n).fill(null) : null;
      (sr.band || []).forEach((pt) => {
        if (pt && Number.isFinite(pt[1]) && Number.isFinite(pt[2]) && pt[0] >= 0 && pt[0] < n) {
          bandDense[Math.round(pt[0])] = [pt[1], pt[2]];
        }
      });
      return { label: sr.label || "", color: sr.color, values: dense, band: bandDense,
               y: dense.map((v) => (v === null ? null : Number(Y(v).toFixed(1)))) };
    }),
  } : null;

  const hoverSvg = hover ? `
    <line class="hover-rule" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + ih}" style="display:none"/>
    ${series.map((sr) => `<circle class="hover-dot" r="3.5" fill="${sr.color}" style="display:none"/>`).join("")}
    <rect class="hover-catch" x="${pad.l}" y="${pad.t}" width="${iw}" height="${ih}" fill="transparent"/>` : "";

  return `<svg viewBox="0 0 ${W} ${H}" style="max-height:${H}px" role="img" data-chart="${id}"
       ${hover ? `data-hover='${esc(JSON.stringify(hoverData))}'` : ""}>
    ${bandSvg}${grid}
    <line class="axis-line" x1="${pad.l}" y1="${pad.t + ih}" x2="${W - pad.r}" y2="${pad.t + ih}"/>
    <line class="axis-line" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ih}"/>
    ${xTicks}${ruleSvg}${areaSvg}${lines}${markSvg}
    ${yTitle ? `<text class="axis-title" x="${pad.l}" y="${pad.t - 2}" text-anchor="start">${esc(yTitle)}</text>` : ""}
    ${hoverSvg}
  </svg>`;
}

/**
 * Hover readout for any chart drawn with `hover: true`.
 *
 * Not a substitute for the numbers: every chart that has this also has
 * the table under it, which is what a keyboard or a screen reader gets.
 * This is for reading a point off the line without counting gridlines.
 */
function attachChartHover(root) {
  root.querySelectorAll("svg[data-hover]").forEach((svg) => {
    let data;
    try {
      data = JSON.parse(svg.getAttribute("data-hover"));
    } catch (err) {
      return;
    }
    const card = svg.closest(".chart") || svg.parentElement;
    if (!card) return;
    if (getComputedStyle(card).position === "static") card.style.position = "relative";
    const tip = document.createElement("div");
    tip.className = "chart-tip";
    tip.hidden = true;
    card.appendChild(tip);

    const rule = svg.querySelector(".hover-rule");
    const dots = [...svg.querySelectorAll(".hover-dot")];
    const VB = 760;  // the viewBox width every chart here is drawn in

    const hide = () => {
      tip.hidden = true;
      if (rule) rule.style.display = "none";
      dots.forEach((d) => { d.style.display = "none"; });
    };

    const show = (event) => {
      const box = svg.getBoundingClientRect();
      if (!box.width) return;
      const vx = ((event.clientX - box.left) / box.width) * VB;
      const step = data.n <= 1 ? 0 : data.iw / (data.n - 1);
      const i = Math.max(0, Math.min(data.n - 1,
        step ? Math.round((vx - data.padL) / step) : 0));
      const x = data.padL + i * step;

      if (rule) {
        rule.setAttribute("x1", x.toFixed(1));
        rule.setAttribute("x2", x.toFixed(1));
        rule.style.display = "";
      }
      const rows = [];
      data.series.forEach((sr, si) => {
        const v = sr.values[i];
        const dot = dots[si];
        if (v === null || v === undefined) {
          if (dot) dot.style.display = "none";
          return;
        }
        if (dot) {
          dot.setAttribute("cx", x.toFixed(1));
          dot.setAttribute("cy", String(sr.y[i]));
          dot.style.display = "";
        }
        const bandAt = sr.band ? sr.band[i] : null;
        rows.push(`<div class="chart-tip-row">
            <span class="sw" style="background:${sr.color}"></span>
            <span class="k">${esc(sr.label || "value")}</span>
            <span class="v">${esc(tipNum(v))}</span>
          </div>`
          + (bandAt ? `<div class="chart-tip-row sub">
            <span class="sw" style="background:transparent"></span>
            <span class="k">95% interval</span>
            <span class="v">${esc(tipNum(bandAt[1]))} – ${esc(tipNum(bandAt[0]))}</span>
          </div>` : ""));
      });
      if (!rows.length) { hide(); return; }
      tip.innerHTML = `<div class="chart-tip-head">${esc(data.labels[i])}</div>${rows.join("")}`;
      tip.hidden = false;

      // Keep the tip inside the card, and off the point it is describing:
      // to the right of the pointer, or flipped to its left when that
      // would run past the edge -- clamping alone parks it on top of the
      // dot it is there to explain.
      const cardBox = card.getBoundingClientRect();
      const px = event.clientX - cardBox.left;
      const right = px + 14;
      const left = right + tip.offsetWidth > cardBox.width - 8
        ? px - tip.offsetWidth - 14
        : right;
      tip.style.left = `${Math.max(8, Math.min(left, cardBox.width - tip.offsetWidth - 8))}px`;
      tip.style.top = `${Math.max(8, event.clientY - cardBox.top - tip.offsetHeight - 12)}px`;
    };

    svg.addEventListener("pointermove", show);
    svg.addEventListener("pointerdown", show);
    svg.addEventListener("pointerleave", hide);
  });
}

/** Four significant figures is enough to read a point off a line. */
function tipNum(v) {
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

/**
 * One scatter chart with real numeric axes on both sides, and an optional
 * fitted line. `points` is [[x, y], ...] in data units.
 *   fit : { slope, intercept, label }  drawn across the plotted x range
 */
function scatterChart({ points, fit = null, height = 200, xTitle = "", yTitle = "",
                        color = "var(--series-1)",
                        id = "s" + Math.random().toString(36).slice(2, 8) }) {
  const pts = points.filter((p) => p && Number.isFinite(p[0]) && Number.isFinite(p[1]));
  if (pts.length < 2) return "";
  const W = 760, H = height;
  const pad = { t: 12, r: 16, b: 34, l: 52 };
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;

  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const fitYs = [];
  if (fit) {
    fitYs.push(fit.intercept + fit.slope * arrayMin(xs), fit.intercept + fit.slope * arrayMax(xs));
  }
  const xa = niceTicks(arrayMin(xs), arrayMax(xs), 4);
  const ya = niceTicks(arrayMin(ys.concat(fitYs)), arrayMax(ys.concat(fitYs)), 4);
  const xSpan = xa.hi - xa.lo || 1;
  const ySpan = ya.hi - ya.lo || 1;
  const X = (v) => pad.l + ((v - xa.lo) / xSpan) * iw;
  const Y = (v) => pad.t + ih - ((v - ya.lo) / ySpan) * ih;

  const grid = ya.ticks.map((v) =>
    `<line class="grid-line" x1="${pad.l}" y1="${Y(v).toFixed(1)}" x2="${W - pad.r}" y2="${Y(v).toFixed(1)}"/>`
    + `<text class="tick-label" x="${pad.l - 7}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${axisNum(v)}</text>`
  ).join("");

  const xTicks = xa.ticks.map((v, i) =>
    `<text class="tick-label" x="${X(v).toFixed(1)}" y="${H - 16}" text-anchor="${
      i === 0 ? "start" : i === xa.ticks.length - 1 ? "end" : "middle"}">${axisNum(v)}</text>`
  ).join("");

  const fitSvg = fit
    ? `<line class="fit-line" x1="${X(xa.lo).toFixed(1)}" y1="${Y(fit.intercept + fit.slope * xa.lo).toFixed(1)}"
             x2="${X(xa.hi).toFixed(1)}" y2="${Y(fit.intercept + fit.slope * xa.hi).toFixed(1)}"/>`
    : "";

  const dots = pts.map((p, i) =>
    `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4" fill="${color}" stroke="var(--surface)" stroke-width="1.5"><title>block ${i + 1}: mean ${axisNum(p[0])}, sd ${axisNum(p[1])}</title></circle>`
  ).join("");

  return `<svg viewBox="0 0 ${W} ${H}" style="max-height:${H}px" role="img" data-chart="${id}">
    ${grid}
    <line class="axis-line" x1="${pad.l}" y1="${pad.t + ih}" x2="${W - pad.r}" y2="${pad.t + ih}"/>
    <line class="axis-line" x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ih}"/>
    ${xTicks}${fitSvg}${dots}
    ${yTitle ? `<text class="axis-title" x="${pad.l}" y="${pad.t - 2}" text-anchor="start">${esc(yTitle)}</text>` : ""}
    ${xTitle ? `<text class="axis-title" x="${W - pad.r}" y="${H - 3}" text-anchor="end">${esc(xTitle)}</text>` : ""}
  </svg>`;
}

/** Simple linear regression, the same one the backend block test runs. */
function olsFit(xs, ys) {
  const n = xs.length;
  if (n < 2) return null;
  const xm = xs.reduce((a, b) => a + b, 0) / n;
  const ym = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sxx += (xs[i] - xm) ** 2; sxy += (xs[i] - xm) * (ys[i] - ym); }
  if (!sxx) return null;
  const slope = sxy / sxx;
  return { slope, intercept: ym - slope * xm };
}

function chartLegend(items) {
  if (items.length < 2) return "";
  return `<div class="legend">${items.map((i) =>
    `<span class="key"><span class="swatch" style="background:${i.color}"></span>${esc(i.label)}</span>`).join("")}</div>`;
}

function chartCard({ title, sub, svg, legend = "", note = "" }) {
  return `<div class="chart">
    <div class="chart-head">
      <span class="chart-title">${esc(title)}</span>
      ${sub ? `<span class="chart-sub">${esc(sub)}</span>` : ""}
    </div>
    ${svg}${legend}
    ${note ? `<div class="mono-note">${note}</div>` : ""}
  </div>`;
}

function renderTargetSVG(t) {
  const n = t.dates.length;
  const validValues = t.values.filter((v) => v !== null && v !== undefined);
  if (!n || !validValues.length) return `<div class="subtle" style="padding:20px 0">No data to plot.</div>`;

  // The diagnostics (outages, outliers, the level shift) were found on the
  // FULL-resolution series, but the plotted series is downsampled for large
  // files -- so their dates are interpolated against the plotted date range
  // rather than looked up in `t.dates`, which would often miss.
  const firstTime = new Date(t.dates[0]).getTime();
  const lastTime = new Date(t.dates[n - 1]).getTime();
  const timeRange = lastTime - firstTime || 1;
  const idxAtDate = (d) => {
    const time = new Date(d).getTime();
    if (Number.isNaN(time)) return null;
    return Math.min(n - 1, Math.max(0, ((time - firstTime) / timeRange) * (n - 1)));
  };
  const valueNear = (i) => {
    const j = Math.round(i);
    for (let k = 0; k < 6; k++) {
      for (const idx of [j - k, j + k]) {
        if (idx >= 0 && idx < n && t.values[idx] !== null && t.values[idx] !== undefined) return t.values[idx];
      }
    }
    return null;
  };

  const bands = (t.outage_runs || []).map((r) => {
    const x0 = idxAtDate(r.start), x1 = idxAtDate(r.end);
    return x0 === null || x1 === null ? null : { x0, x1, kind: "outage" };
  }).filter(Boolean);

  const marks = (t.outliers || []).map((o) => {
    const x = idxAtDate(o.date);
    const y = o.value !== null && o.value !== undefined ? o.value : valueNear(x);
    return x === null || y === null ? null : { x, y, kind: "outlier" };
  }).filter(Boolean);

  const rules = [];
  if (t.level_shift && t.level_shift.detected) {
    const x = idxAtDate(t.level_shift.date);
    if (x !== null) rules.push({ x, label: "level shift" });
  }

  const svg = lineChart({
    labels: t.dates,
    series: [{ points: t.values.map((v, i) => (v === null || v === undefined ? null : [i, v])),
               color: "var(--series-1)", label: "target" }],
    bands, marks, rules, height: 210,
  });

  // Status overlays get a word as well as a colour -- an amber ring means
  // nothing on its own, and two of these colours are sub-3:1 on the light
  // surface by design.
  const keys = [];
  if (bands.length) keys.push(`<span class="key"><span class="swatch" style="background:var(--critical);opacity:.35"></span>recording outage (${bands.length})</span>`);
  if (marks.length) keys.push(`<span class="key"><span class="swatch" style="background:none;box-shadow:inset 0 0 0 2px var(--warning);border-radius:50%"></span>flagged outlier (${marks.length})</span>`);
  if (rules.length) keys.push(`<span class="key"><span class="swatch" style="background:var(--ink-muted)"></span>level shift</span>`);

  return svg + (keys.length ? `<div class="legend">${keys.join("")}</div>` : "");
}

function renderHistogramKDE(hist, kde) {
  const counts = hist.counts || [];
  const maxCount = Math.max(...counts, 1);
  const bars = counts.map((c) => `<i style="flex:1;background:var(--series-1);opacity:.28;height:${Math.max(2, (c / maxCount) * 100)}%"></i>`).join("");
  let kdeSvg = "";
  if (kde.x && kde.x.length > 1) {
    const maxY = Math.max(...kde.y, 1e-9);
    const W = 200, H = 62;
    const pts = kde.x.map((_, i) => `${((i / (kde.x.length - 1)) * W).toFixed(1)},${(H - (kde.y[i] / maxY) * H).toFixed(1)}`).join(" ");
    kdeSvg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%"><polyline points="${pts}" fill="none" stroke="var(--series-1)" stroke-width="2"/></svg>`;
  }
  return `<div style="position:relative;height:62px;margin-top:5px"><div style="position:absolute;inset:0;display:flex;gap:2px;align-items:flex-end">${bars}</div>${kdeSvg}</div>`;
}

function renderBoxplotSVG(bp) {
  const lo = bp.whisker_low, hi = bp.whisker_high;
  const range = hi - lo || 1;
  const pct = (v) => Math.min(100, Math.max(0, ((v - lo) / range) * 100));
  const q1p = pct(bp.q1), q3p = pct(bp.q3), medp = pct(bp.median);
  const outlierMarks = (bp.outliers || [])
    .slice(0, 20)
    .map((v) => `<div style="position:absolute;top:24px;left:${pct(v).toFixed(1)}%;width:6px;height:6px;border-radius:50%;border:1.5px solid var(--warning);transform:translateX(-50%)"></div>`)
    .join("");
  return `
    <div style="position:relative;height:62px;margin-top:5px">
      <div style="position:absolute;top:26px;left:0;right:0;height:1.5px;background:var(--ink)"></div>
      <div style="position:absolute;top:14px;left:${q1p}%;width:${Math.max(1, q3p - q1p)}%;height:26px;border:1.5px solid var(--ink);background:var(--surface)"></div>
      <div style="position:absolute;top:14px;left:${medp}%;width:1.5px;height:26px;background:var(--ink)"></div>
      ${outlierMarks}
    </div>
  `;
}

function renderTop10Bars(topValues) {
  const max = Math.max(...topValues.map((t) => t.count), 1);
  return `
    <div style="display:flex;flex-direction:column;gap:3px;margin-top:6px">
      ${topValues
        .map(
          (t) => `
        <div style="display:flex;align-items:center;gap:6px;font:11px 'IBM Plex Mono',monospace;color:#666">
          <span style="width:78px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(t.value)}">${esc(t.value)}</span>
          <span style="flex:1;background:#f4f3f1;border-radius:2px;overflow:hidden"><span style="display:block;height:10px;width:${((t.count / max) * 100).toFixed(0)}%;background:#888"></span></span>
          <span>${fmtNum(t.count)}</span>
        </div>`
        )
        .join("")}
    </div>
  `;
}

function renderColumnDetail(c) {
  if (c.kind === "numeric") {
    return `
      <div class="detail-drawer">
        <div class="title-row"><span style="font:400 17px Kalam,cursive">${esc(c.column)} — detail</span><span class="mono-note">DRAWER</span></div>
        <div class="stat-grid4">
          <div class="mini-stat"><div class="k">n / missing</div>${fmtNum(c.count)} · ${fmtNum(c.missing)} (${c.missing_pct}%)</div>
          <div class="mini-stat"><div class="k">mean / median</div>${fmtNum2(c.mean)} · ${fmtNum2(c.median)}</div>
          <div class="mini-stat"><div class="k">std / IQR</div>${fmtNum2(c.std)} · ${fmtNum2(c.iqr)}</div>
          <div class="mini-stat"><div class="k">min / max</div>${fmtNum2(c.min)} · ${fmtNum2(c.max)}</div>
          <div class="mini-stat"><div class="k">25% / 75%</div>${fmtNum2(c.p25)} · ${fmtNum2(c.p75)}</div>
          <div class="mini-stat"><div class="k">skew / kurt</div>${fmtNum2(c.skew)} · ${fmtNum2(c.kurtosis)}</div>
          <div class="mini-stat"><div class="k">zeros</div>${fmtNum(c.zero_count)} (${c.zero_pct}%)</div>
          <div class="mini-stat"><div class="k">negatives</div>${fmtNum(c.negative_count)}</div>
        </div>
        <div style="display:flex;gap:9px;margin-top:8px;flex-wrap:wrap">
          <div class="mini-panel" style="flex:1.4;min-width:160px"><div class="k">HISTOGRAM + KDE</div>${renderHistogramKDE(c.histogram, c.kde)}</div>
          <div class="mini-panel" style="flex:1;min-width:120px"><div class="k">BOXPLOT</div>${renderBoxplotSVG(c.boxplot)}</div>
        </div>
      </div>
    `;
  }
  if (c.kind === "categorical") {
    return `
      <div class="detail-drawer">
        <div class="mono-note">cardinality ${fmtNum(c.cardinality)} · mode "${esc(c.mode)}" (${fmtNum(c.mode_count)}) · missing ${c.missing_pct}%</div>
        ${renderTop10Bars(c.top_values)}
      </div>
    `;
  }
  if (c.kind === "boolean") {
    return `
      <div class="detail-drawer">
        <div class="mono-note">True ${c.true_pct}% (${fmtNum(c.true_count)}) · False ${c.false_pct}% (${fmtNum(c.false_count)}) · missing ${c.missing_pct}%</div>
      </div>
    `;
  }
  return `
    <div class="detail-drawer">
      <div class="mono-note">${esc(c.min)} → ${esc(c.max)} · span ${fmtNum(c.span_days)} days · freq ${esc(c.freq_label)} (${esc(c.freq_alias || "irregular")}) · ${fmtNum(c.gap_count)} gaps, longest ${fmtNum(c.longest_gap_periods)}</div>
    </div>
  `;
}

function renderColumnReportRow(c) {
  const isOpen = state.profileDrillIn === c.column;
  const typeLabel =
    c.kind === "numeric" ? "numeric"
    : c.kind === "categorical" ? `category · ${fmtNum(c.cardinality)}`
    : c.kind === "boolean" ? "boolean"
    : c.freq_label || "datetime";
  const missingCell = c.kind === "datetime" ? `${fmtNum(c.gap_count)} gaps · longest ${fmtNum(c.longest_gap_periods)}` : `${c.missing_pct}%`;
  const roleTag = c.role === "target" ? `<span class="mono-note" style="color:var(--blue);margin-left:6px">target</span>` : "";
  const rowHtml = `
    <tr class="${c.role === "target" ? "target-row" : ""}">
      <td>${esc(c.column)}${roleTag}</td>
      <td class="mono-note">${esc(typeLabel)}</td>
      <td class="mono-note" style="${c.kind !== "datetime" && c.missing_pct > 20 ? "color:var(--red-ink)" : ""}">${missingCell}</td>
      <td><span class="pill small ghost" data-action="drill-in" data-col="${esc(c.column)}">${isOpen ? "close" : "open"}</span></td>
    </tr>
  `;
  return rowHtml + (isOpen ? `<tr><td colspan="4">${renderColumnDetail(c)}</td></tr>` : "");
}

function renderScreen7() {
  if (!state.profileColumns || !state.profileTarget) {
    return `<div class="card"><span class="spinner-line">profiling the cleaned data…</span></div>`;
  }
  const t = state.profileTarget;
  const targetCol = state.confirmed.target_column;

  const scope = state.profileColumnsScope || {};
  const pooled = !!scope.pooled && t.available_series.length > 1;
  // The picker now governs the whole screen, so the selected value is the
  // COLUMN scope -- the one that has a pooled option -- rather than the
  // chart's series. The chart has no pooled view, so it stays on whatever
  // real series was last chosen and says so.
  const scopeKey = pooled ? ALL_SERIES : (scope.series_key || t.series_key);
  const scopeLabel = pooled
    ? `all ${t.available_series.length} series (pooled)`
    : ((t.available_series.find((s) => s.key === scopeKey) || {}).label || "—");
  const seriesLabel =
    t.available_series.length > 1
      ? `<label class="pill" style="position:relative">
          ${esc(scopeLabel)} ▾
          <select data-action="profile-series" style="position:absolute;inset:0;opacity:0;cursor:pointer">
            ${t.available_series.map((s) => `<option value="${esc(s.key)}" ${!pooled && s.key === scopeKey ? "selected" : ""}>${esc(s.label)} (${s.length})</option>`).join("")}
            <option value="${ALL_SERIES}" ${pooled ? "selected" : ""}>all ${t.available_series.length} series (pooled)</option>
          </select>
        </label>`
      : "";

  const badges = [];
  if (t.outage_runs.length) badges.push(`<span class="pill chip" style="border-color:var(--red);color:var(--red-ink)">${t.outage_runs.length} outage run${t.outage_runs.length === 1 ? "" : "s"}</span>`);
  if (t.outliers.length) badges.push(`<span class="pill chip" style="border-color:var(--amber);color:var(--amber-ink)">${t.outliers.length} outlier${t.outliers.length === 1 ? "" : "s"}</span>`);
  if (t.level_shift.detected) badges.push(`<span class="pill chip">level shift ~${esc(t.level_shift.date)}</span>`);
  if (t.variance_change.detected) badges.push(`<span class="pill chip dashed">variance ${t.variance_change.ratio > 1 ? "rising" : "falling"}</span>`);
  if (!badges.length) badges.push(`<span class="pill chip dashed">no anomalies flagged</span>`);

  const columnRows = state.profileColumns.map(renderColumnReportRow).join("");

  /** One series' column report: the target plot and every column's
   *  profile, drawn identically whether it is the whole screen (single
   *  series) or an opened row of the table. */
  const body = () => `
      <div class="op-card">
        <div class="title-row">
          <span class="op-title">Target over time — ${esc(targetCol)}${
            pooled ? ` · ${esc((t.available_series.find((s) => s.key === t.series_key) || {}).label || "")}` : ""
          }</span>
          ${isPanel() ? "" : seriesLabel}
        </div>
        <div class="target-plot">${renderTargetSVG(t)}</div>
        <div class="mono-note" style="display:flex;justify-content:space-between">
          <span>${esc(t.dates[0] || "")}</span><span>${esc(t.dates[t.dates.length - 1] || "")}</span>
        </div>
        <div class="pill-row">${badges.join("")}</div>
        <div class="subtle">Flags are detected, not decided. Nothing is filled or clipped in Phase C.</div>
      </div>

      <div class="op-card">
        <div class="title-row">
          <span class="op-title">10 · Column report</span>
          ${t.available_series.length > 1
            ? `<span class="mono-note">${pooled
                ? `every series · ${scope.rows != null ? scope.rows : "?"} rows`
                : `${esc(scopeLabel)} only · ${scope.rows != null ? scope.rows : "?"} rows`}</span>`
            : ""}
        </div>
        ${pooled ? `<div class="banner warn">Pooled across every series. Counts and distinct values are
          file-wide and correct here — but a numeric column's mean, spread and outlier flags mix the
          series together: the spread you see is mostly the gap <i>between</i> series, not variation
          within any one of them, and the pooled whiskers are wide enough that nothing trips them.
          Pick a series above for the numbers a model actually sees.</div>` : ""}
        <div class="dtype-table-wrap">
          <table class="dtype-table profile-table">
            <thead><tr><th>COLUMN</th><th>TYPE</th><th>MISSING</th><th></th></tr></thead>
            <tbody>${columnRows}</tbody>
          </table>
        </div>
      </div>
  `;

  // The dialog carries the screen's own forward button, so a series can
  // be opened, worked through, and the step advanced without dismissing
  // the dialog first -- the scrim covers the footer, so otherwise every
  // step costs an extra click. It is the SAME markup in both places,
  // built once here: two copies would be two chances for the dialog to
  // send you somewhere the footer does not.
  const forward = `<button class="pill dark" data-action="next-missingness" ${state.busy ? "disabled" : ""}>${state.busy ? "Loading…" : "Next: missingness →"}</button>`;

  const flagCount = t.outage_runs.length + t.outliers.length + (t.level_shift.detected ? 1 : 0) + (t.variance_change.detected ? 1 : 0);
  return `
    ${pageHead({ title: "Column report",
      lede: isPanel()
        ? `${(state.seriesOptions || []).length} series — open one for its target plot and every column's profile. Nothing here changes your data.`
        : "A read of every column after cleaning. Nothing here changes your data — it shows what Prepare has to deal with." })}
    ${kpiStrip([
      { label: "Series", value: fmtNum(t.available_series.length || 1) },
      { label: "Periods", value: fmtNum(t.dates.length), sub: `${esc(t.dates[0] || "")} → ${esc(t.dates[t.dates.length - 1] || "")}` },
      { label: "Columns", value: fmtNum(state.profileColumns.length) },
      { label: "Flags", value: fmtNum(flagCount), tone: flagCount ? "warn" : "good", sub: flagCount ? "detected, not decided" : "nothing flagged" },
    ])}
    ${isPanel() ? renderColumnReportTable(body, forward) : body()}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-5">← Back</button>`, forward, "read-only — profiling changes nothing")}
  `;
}

/**
 * Step 10 as a table. The row carries the numbers the pooled view used
 * to blur -- each series' own mean, spread and range -- and the pooled
 * view survives as its own row, because "20 distinct SKUs" and the date
 * cadence are only true file-wide.
 */
function renderColumnReportTable(body, forward = "") {
  const options = state.seriesOptions || [];
  const summary = state.diagnosticsSummary || [];
  const openKey = openSeriesFor(state.screen);
  const scope = state.profileColumnsScope || {};
  const num = (v, dp) => (v == null ? "—" : Number(v).toFixed(dp));

  const rows = options.map((o) => {
    const d = summary.find((r) => r.series_key === o.key) || {};
    const i = d.intermittency || {};
    const out = d.outliers || {};
    const flags = [];
    if (out.flagged) flags.push(`${out.flagged} outlier${out.flagged === 1 ? "" : "s"}`);
    if ((d.missing_observations || {}).target_missing_pct) {
      flags.push(`${num(d.missing_observations.target_missing_pct, 1)}% missing`);
    }
    if (i.low_confidence) flags.push("low confidence");
    return {
      key: o.key,
      cells: [
        `<b>${esc(o.label)}</b>`,
        `<span class="mono-note">${o.length.toLocaleString()}</span>`,
        `<span class="mono-note">${esc(i.label || "—")}</span>`,
        flags.length
          ? `<span class="pill small amber">${esc(flags.join(" · "))}</span>`
          : `<span class="mono-note">nothing flagged</span>`,
      ],
    };
  });

  // The whole file, kept deliberately: a numeric column's pooled spread
  // is misleading for a panel, but cardinality and cadence are not.
  rows.push({
    key: ALL_SERIES,
    cells: [
      `<b style="color:var(--ink-2)">All series (pooled)</b>`,
      `<span class="mono-note">${(scope.rows != null && scope.pooled ? scope.rows : "").toLocaleString?.() || "—"}</span>`,
      `<span class="mono-note">—</span>`,
      `<span class="mono-note">file-wide — a numeric column's spread here is mostly the gap between series</span>`,
    ],
  });

  return renderSeriesTable({
    headers: [
      { label: "Series", width: "200px" },
      { label: "Rows", width: "100px" },
      { label: "Pattern", width: "140px" },
      { label: "Flags" },
    ],
    rows,
    openKey,
    action: "column-report-open",
    title: "10 · Column report",
    forward,
    renderPanel: (r) =>
      (scopeIsRow(scope, r.key) && state.profileColumns)
        ? body()
        : `<span class="spinner-line">loading ${esc(r.key === ALL_SERIES ? "every series" : r.key)}…</span>`,
  });
}

function renderScreen8() {
  if (!state.profileMissingness) return `<div class="card"><span class="spinner-line">checking missingness…</span></div>`;
  const shown = state.profileMissingness.filter((f) => f.pattern !== "none");
  const needDecision = shown.filter((f) => f.decision_options.length > 0);
  const decisions = profileDecisionsForScope();
  const outstanding = needDecision.filter((f) => !decisions[f.column]).length;

  const scope = state.missingnessScope || {};
  const available = scope.available_series || [];
  const pooled = !!scope.pooled && available.length > 1;
  const scopeLabel = pooled
    ? `all ${available.length} series (pooled)`
    : ((available.find((x) => x.key === scope.series_key) || {}).label || "—");
  const picker = available.length > 1
    ? `<label class="pill" style="position:relative">
        ${esc(scopeLabel)} ▾
        <select data-action="missingness-series" style="position:absolute;inset:0;opacity:0;cursor:pointer">
          ${available.map((x) => `<option value="${esc(x.key)}" ${!pooled && x.key === scope.series_key ? "selected" : ""}>${esc(x.label)} (${x.length})</option>`).join("")}
          <option value="${ALL_SERIES}" ${pooled ? "selected" : ""}>all ${available.length} series (pooled)</option>
        </select>
      </label>`
    : "";

  const cards = shown
    .map((f) => {
      const isOutage = f.pattern === "clustered" && f.role === "target";
      const cardClass = isOutage ? "banner error" : f.is_sparse ? "banner warn" : "op-subpanel";
      const title = isOutage
        ? `${esc(f.column)} · clustered — 1 run of ${fmtNum(f.longest_run)} periods${f.biggest_run ? ` (${esc(f.biggest_run.start)} – ${esc(f.biggest_run.end)})` : ""}`
        : f.is_sparse
          ? `${esc(f.column)} · ${f.missing_pct}% missing, ${fmtNum(f.run_count)} run${f.run_count === 1 ? "" : "s"}`
          : `${esc(f.column)} · ${f.pattern} — ${fmtNum(f.run_count)} run${f.run_count === 1 ? "" : "s"}`;

      const decisionPills = f.decision_options
        .map((opt) => {
          const active = decisions[f.column] === opt;
          const cls = isOutage || f.is_sparse ? "on-red" : "";
          return `<span class="pill small ${active ? "dark" : cls}" data-action="profile-decision" data-col="${esc(f.column)}" data-decision="${opt}">${esc(PROFILE_DECISION_LABELS[opt] || opt)}</span>`;
        })
        .join("");

      return `
        <div class="${cardClass} miss-card">
          <div class="dv-line" style="font-size:16px">${title}</div>
          ${f.recommendation ? `<div class="dv-line">${esc(f.recommendation)}</div>` : ""}
          ${decisionPills ? `<div class="pill-row">${decisionPills}</div>` : `<div class="mono-note">longest run ${fmtNum(f.longest_run)} · safe for interpolation in Phase D (after the split)</div>`}
        </div>
      `;
    })
    .join("");

  const body = () => `
      ${available.length > 1 ? `<div class="mono-note">${pooled
        ? `every series · ${scope.rows != null ? scope.rows : "?"} rows`
        : `${esc(scopeLabel)} only · ${scope.rows != null ? scope.rows : "?"} rows`} · answers are recorded for this scope</div>` : ""}
      ${pooled ? `<div class="banner warn">Pooled across every series, which can hide the finding rather
        than blur it: a regressor missing for one series in twenty reads as 5% here — "isolated nulls, safe
        to interpolate" — when for that one series it is a total outage and the column is unusable. Open a
        series row to see it.</div>` : ""}
      ${cards || `<div class="subtle">No missing values in any confirmed column.</div>`}
  `;

  const forward = `<button class="pill dark" data-action="record-continue" ${state.busy ? "disabled" : ""}>${state.busy ? "Recording…" : "Record & continue →"}</button>`;

  return `
    ${pageHead({ title: "Missingness — scattered or clustered?",
      lede: `Scattered gaps are safe to interpolate after the split; a long clustered run is an outage and needs a decision.${isPanel() ? ` Answers are recorded per series.` : ""}`,
      actions: isPanel() ? "" : picker })}
    ${kpiStrip([
      { label: "Columns with gaps", value: fmtNum(shown.length) },
      { label: "Need a decision", value: fmtNum(needDecision.length) },
      { label: "Still open", value: fmtNum(outstanding), tone: outstanding ? "warn" : "good" },
    ])}
    ${isPanel() ? renderMissingnessTable(body, forward) : panel("Findings", body())}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-7">← Back</button>`, forward,
      `${shown.length} finding${shown.length === 1 ? "" : "s"} · ${outstanding} need${outstanding === 1 ? "s" : ""} a decision`)}
  `;
}

/**
 * Step 11 as a table. The row says what the finding IS for that series,
 * which pooling could hide outright: a column absent for one series in
 * twenty reads as 5% file-wide, and as a total outage for the one series
 * that has it.
 */
function renderMissingnessTable(body, forward = "") {
  const scope = state.missingnessScope || {};
  const available = scope.available_series || state.seriesOptions || [];
  const summary = state.diagnosticsSummary || [];
  const openKey = openSeriesFor(state.screen);
  const num = (v, dp) => (v == null ? "—" : Number(v).toFixed(dp));

  const rows = available.map((o) => {
    const d = summary.find((r) => r.series_key === o.key) || {};
    const m = d.missing_observations || {};
    const answered = Object.keys(state.profileDecisions[o.key] || {}).length;
    const pct = m.target_missing_pct;
    return {
      key: o.key,
      cells: [
        `<b>${esc(o.label)}</b>`,
        `<span class="mono-note">${o.length.toLocaleString()}</span>`,
        pct
          ? `<span class="pill small ${pct >= 50 ? "on-red" : "amber"}">${num(pct, 1)}% missing</span>`
          : `<span class="mono-note">0%</span>`,
        answered
          ? `<span class="mono-note">${answered} recorded</span>`
          : `<span class="mono-note">no answer recorded</span>`,
      ],
    };
  });

  rows.push({
    key: ALL_SERIES,
    cells: [
      `<b style="color:var(--ink-2)">All series (pooled)</b>`,
      `<span class="mono-note">${scope.pooled && scope.rows != null ? scope.rows.toLocaleString() : "—"}</span>`,
      `<span class="mono-note">file-wide</span>`,
      `<span class="mono-note">a one-series outage reads as a few percent here</span>`,
    ],
  });

  return renderSeriesTable({
    headers: [
      { label: "Series", width: "200px" },
      { label: "Rows", width: "100px" },
      { label: "Target missing", width: "160px" },
      { label: "Decisions" },
    ],
    rows,
    openKey,
    action: "missingness-open",
    title: "11 · Missingness",
    forward,
    renderPanel: (r) =>
      (scopeIsRow(scope, r.key) && state.profileMissingness)
        ? body()
        : `<span class="spinner-line">loading ${esc(r.key === ALL_SERIES ? "every series" : r.key)}…</span>`,
  });
}

function renderScreen9() {
  const c = state.confirmed;
  const a = state.cleanApplied;
  const s = c.series_stats;
  const summary = c.group_keys.length
    ? `${c.group_keys.join(" × ")} → ${fmtNum(s.n_series)} series, ${fmtNum(s.total_rows)} rows (longest ${fmtNum(s.longest)}, shortest ${fmtNum(s.shortest)})`
    : `1 series, ${fmtNum(s.total_rows)} rows`;

  const cleanedSummary = a
    ? `rows              ${fmtNum(a.final_shape.rows)} (after dtype fixes, dedup, asfreq, truncate)
frequency         ${a.frequency.is_irregular ? "irregular" : a.frequency.alias}
truncated         ${a.truncate.applied ? `yes — dropped through ${a.truncate.last_usable_period}` : "no"}`
    : "";

  const decisions = state.profileRecorded ? state.profileRecorded.decisions : {};
  const decisionLines = Object.entries(decisions)
    .map(([col, d]) => `  ${col.padEnd(16)} ${PROFILE_DECISION_LABELS[d] || d}`)
    .join("\n");
  const profileSummary = state.profileRecorded
    ? `\nmissingness decisions (${state.profileRecorded.recorded})${decisionLines ? "\n" + decisionLines : " — none needed"}`
    : "";

  const kv = (k, v) => `<div class="sum-row"><span class="sum-k">${esc(k)}</span><span class="sum-v">${v}</span></div>`;
  return `
    ${pageHead({ title: "Profiling recorded", eyebrow: "Profile · done",
      lede: `${esc(state.filename)} is cleaned, profiled, and ready for the train/test split.` })}
    ${kpiStrip([
      { label: "Series", value: fmtNum(s.n_series || 1) },
      { label: "Rows", value: fmtNum(a ? a.final_shape.rows : s.total_rows), sub: a ? "after cleaning" : "" },
      a ? { label: "Frequency", value: a.frequency.is_irregular ? "irregular" : a.frequency.alias } : null,
      state.profileRecorded ? { label: "Missingness decisions", value: fmtNum(state.profileRecorded.recorded) } : null,
    ])}
    ${withSide(panel("Columns", `
        ${kv("Date column", esc(c.date_column))}
        ${kv("Target column", esc(c.target_column))}
        ${kv("Group keys", esc(c.group_keys.join(", ") || "(none)"))}
        ${kv("Regressors", esc(c.regressors.join(", ") || "(none)"))}
        ${kv("Series", esc(summary))}`),
      a || state.profileRecorded ? panel("Cleaning & profiling", `
        ${a ? kv("Truncated", a.truncate.applied ? `yes — dropped through ${esc(a.truncate.last_usable_period)}` : "no") : ""}
        ${Object.entries(decisions).map(([col, d]) => kv(col, esc(PROFILE_DECISION_LABELS[d] || d))).join("") || (state.profileRecorded ? `<div class="sub">No missingness decisions were needed.</div>` : "")}`) : "")}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-8">← Back</button>
        <button class="pill ghost" data-action="start-over">Start over</button>`,
      `<button class="pill dark" data-action="next-split">Next: split →</button>`)}
  `;
}

// ------------------------------------------------- Phase D: step 12 — split
function renderSplitBar(r) {
  const byLabel = {};
  for (const w of r.windows) byLabel[w.label] = w;
  // Two boundaries, not three. There is no fixed validation block: folds
  // are cut from the pre-test region at run time, so drawing a static
  // third window would have been a fiction -- and at h=1 it was a
  // one-row fiction.
  const train = byLabel.train, test = byLabel.test;
  return `
    <div class="split-bar">
      <div class="split-bar-seg train" style="flex-grow:${Math.max(train.pct, 1)}">train ${train.pct >= 12 ? `${fmtNum(train.rows)} · ${train.pct}%` : ""}</div>
      ${test && test.rows ? `<div class="split-bar-seg test" style="flex-grow:${Math.max(test.pct, 4)}">test ${fmtNum(test.rows)}</div>` : ""}
    </div>
    <div class="split-bar-dates">
      <span>${esc(train.start || "")} → ${esc(train.end || "")}</span>
      ${test && test.rows ? `<span>${esc(test.start)} → ${esc(test.end)}</span>` : ""}
    </div>
  `;
}

// h is a count of PERIODS, never calendar months -- the backend slices
// `unique_periods[-h]`, so on a daily series h=1 is one day. The label read
// "months" unconditionally, which made h=1 on daily data look like a
// one-month horizon when it was a one-day one.
const HORIZON_UNITS = {
  hourly: ["hour", "hours"],
  daily: ["day", "days"],
  weekly: ["week", "weeks"],
  monthly: ["month", "months"],
  quarterly: ["quarter", "quarters"],
  yearly: ["year", "years"],
};

function horizonUnitLabel(n) {
  const label = state.frequency && state.frequency.label;
  const pair = HORIZON_UNITS[label] || ["period", "periods"];
  return n === 1 ? pair[0] : pair[1];
}

// The two-box horizon: a count and a unit, with the resulting PERIOD COUNT
// always on screen. Hiding that number behind a unit label is what produced
// the original defect -- "1 months" over a value the pipeline read as one
// period.
function horizonUnitSelect(r) {
  const units = (r && r.available_units) || [];
  const opts = units.length ? units : ["period"];
  const cur = state.splitHorizonUnit;
  return `
    <select data-action="split-horizon-unit" ${state.busy || !units.length ? "disabled" : ""}>
      ${opts.map((u) => {
        const [sg, pl] = UNIT_WORDS[u] || [u, u + "s"];
        const label = state.splitHorizonCount === 1 ? sg : pl;
        return `<option value="${esc(u)}" ${cur === u ? "selected" : ""}>${esc(label)}</option>`;
      }).join("")}
    </select>`;
}

const UNIT_WORDS = {
  period: ["period", "periods"], hour: ["hour", "hours"], day: ["day", "days"],
  week: ["week", "weeks"], month: ["month", "months"], quarter: ["quarter", "quarters"],
  half_year: ["half-year", "half-years"], year: ["year", "years"],
};

function horizonConversionLine(r) {
  if (!r) return "";
  return `<div class="mono-note ok">${esc(r.horizon_explain)}</div>${
    r.units_note ? `<div class="mono-note">${esc(r.units_note)}</div>` : ""
  }`;
}

// test size / fold size / fold count, with the data budget recomputed live
// so an impossible combination is visible as arithmetic, here, rather than
// as a failure three screens later.
/**
 * The size boxes, drawn from a good split when there is one and from the
 * REFUSAL when there is not.
 *
 * This used to return "" whenever `r` was null, and the rejection banner
 * lived inside it. So the one case where the user most needs these boxes
 * -- the very first split is too big for the file, and there is no
 * previous good result to fall back on -- rendered no controls, no
 * reason, and a "computing the split..." spinner that never resolved.
 * A dead end on a correctable input.
 */
/** What the current holiday choice is actually generating, in words. */
function holidayNote(ft) {
  const country = ft.config.country;
  if (!country) return "off — no holiday features. Calendar and lag features are unaffected.";
  const coarse = !["hourly", "daily", "weekly"].includes(ft.cadence || "");
  if (coarse) {
    return `${country} · holiday COUNT per period only — at this cadence a fixed-date holiday `
      + `falls in the same period every year, so a named flag would just restate the calendar features.`;
  }
  return `${country} · is_holiday, days to/since, and the named-holiday flags. `
    + `Pick (none) if this series has nothing to do with ${country} holidays — a calendar from the `
    + `wrong country is not a weak feature, it is a wrong one.`;
}

function windowSizeControls(r) {
  const d = state.splitErrorDetail;
  const src = r || d;
  if (!src) return "";
  const floor = src.min_eval_points;
  const testSize = r ? r.eval_size : d.test_size;
  const foldSize = r ? r.fold_size : d.fold_size;
  const nFolds = r ? r.n_folds : d.n_folds;
  const gateFloor = src.gate_floor;
  const needed = r ? r.periods_needed : d.periods_needed;
  const total = src.total_periods;
  const trainRows = r ? r.windows.find((w) => w.label === "train") : null;
  const spare = total - needed;

  // What would actually fit. The refusal names the sum; it does not name
  // a way out, and "reduce the fold count" is not much help without the
  // number. Folds are the cheapest thing to give up, so solve for them.
  let suggestion = "";
  if (!r && d && needed > total) {
    const room = total - testSize - gateFloor;
    const fits = Math.floor(room / foldSize);
    suggestion = fits >= 1
      ? `<div class="mono-note">Largest that fits at these window sizes: <b>${fits} fold${fits === 1 ? "" : "s"}</b>
           (${fmtNum(testSize)} + ${fits} × ${fmtNum(foldSize)} + ${fmtNum(gateFloor)} = ${fmtNum(testSize + fits * foldSize + gateFloor)} of ${fmtNum(total)}).</div>`
      : `<div class="mono-note">Even one fold does not fit at these sizes: ${fmtNum(testSize)} test + ${fmtNum(foldSize)} fold + ${fmtNum(gateFloor)} train
           = ${fmtNum(testSize + foldSize + gateFloor)}, and the file has ${fmtNum(total)}. Shorten the horizon, lower m, or supply more history.</div>`;
  }

  return `
    <div class="grid3" style="margin-top:6px">
      <div class="field">
        <label>TEST SIZE</label>
        <input type="number" min="${floor}" id="splitTestSize" value="${testSize}" data-action="split-window-size" data-key="test_size" />
      </div>
      <div class="field">
        <label>FOLD SIZE</label>
        <input type="number" min="${floor}" id="splitFoldSize" value="${foldSize}" data-action="split-window-size" data-key="fold_size" />
      </div>
      <div class="field">
        <label>FOLDS</label>
        <input type="number" min="1" id="splitNFolds" value="${nFolds}" data-action="split-window-size" data-key="n_folds" />
      </div>
    </div>
    <div class="mono-note">budget: ${fmtNum(testSize)} test + ${nFolds} × ${fmtNum(foldSize)} folds + ${fmtNum(gateFloor)} first-fold train = <b>${fmtNum(needed)}</b> of ${fmtNum(total)} periods${
      r && spare >= 0 ? ` · ${fmtNum(spare)} spare, leaving ${fmtNum(trainRows ? trainRows.rows : 0)} rows before test` : ""
    }</div>
    <div class="mono-note">minimum ${floor} scored points per window. Below that a score is not a weaker measurement, it is a different quantity — coverage on a handful of points can only take a few discrete values.</div>
    ${suggestion}`;
}

function splitErrorBanner(r) {
  if (!state.splitError) return "";
  return `<div class="banner error" style="margin-top:10px">
      <div class="dv-line">${r ? "Rejected — the split below is still the last valid one" : "This file is too short for the default split"}</div>
      <div class="mono-note">${esc(state.splitError)}</div>
      ${r ? "" : `<div class="mono-note">Change the boxes above and it recomputes — nothing has been locked.</div>`}
    </div>`;
}

function renderScreen10() {
  const r = state.splitResult;

  const windowRows = r
    ? r.windows
        .map(
          (w) => `
        <tr>
          <td>${esc(w.label)}</td>
          <td>${fmtNum(w.rows)}</td>
          <td>${esc(w.start || "—")}</td>
          <td>${esc(w.end || "—")}</td>
          <td>${w.pct}%</td>
        </tr>`
        )
        .join("")
    : "";

  const purpose = `
    <div class="mono-note">purpose: train → model fitting and, via the folds cut inside it, model selection and hyperparameter comparison · test → final unbiased evaluation, touched exactly once</div>
  `;

  const assertLine = r
    ? `<div class="mono-note" style="color:${r.assertion_holds ? "#4a8a4a" : "var(--red-ink)"}">assert train.max &lt; test.min ${r.assertion_holds ? "✓" : "✗"} · no shuffling · test touched once</div>`
    : "";

  const cvNote = r && r.below_gate_count
    ? `<div class="banner warn">
        <div class="dv-line">${fmtNum(r.below_gate_count)} of ${fmtNum(r.n_series)} series fall below the gate → not modelled</div>
        <div class="mono-note">No tiny holdout is forced. Shortest series: ${fmtNum(r.shortest_series_train_periods)} train period${r.shortest_series_train_periods === 1 ? "" : "s"}. A "train: few rows" line here usually means the inferred frequency is wrong — check step 8.</div>
      </div>`
    : "";

  const noValTest = r && !r.has_validation_test
    ? `<div class="banner warn"><div class="dv-line">No test window could be carved — every row stays in train.</div></div>`
    : "";

  // The fold layout is the part the old three-window table hid: with h=1
  // it showed "validation: 1 row" and gave no hint that there was enough
  // history for four folds of sixty.
  const foldRows = r && r.fold_plan && r.fold_plan.length
    ? `<div class="dv-line" style="margin-top:10px">folds — ${r.fold_plan.length} × ${r.eval_size} rows, rolling origin, cut from the ${fmtNum(r.windows.find((w) => w.label === "train").rows)} rows before test</div>
       <div class="dtype-table-wrap">
         <table class="dtype-table profile-table">
           <thead><tr><th>FOLD</th><th>TRAIN</th><th>VALIDATE</th><th>FROM</th><th>TO</th></tr></thead>
           <tbody>${r.fold_plan.map((f) => `
             <tr><td>fold ${f.index}</td><td>${fmtNum(f.train_periods)}</td><td>${f.validate_periods}</td>
                 <td>${esc(f.validate_start_date)}</td><td>${esc(f.validate_end_date)}</td></tr>`).join("")}
           </tbody>
         </table>
       </div>`
    : "";

  const evalLine = r
    ? `<div class="mono-note">${
        r.floor_applied
          ? `evaluation window floored to ${r.eval_size} rows (h=${r.horizon} would give ${r.horizon}). h is how far ahead each forecast reaches; this is how many forecasts get scored — a metric needs at least ${r.min_eval_points} observations to mean anything.`
          : `evaluation window = ${r.eval_size} rows, taken from h (already at or above the ${r.min_eval_points}-row floor).`
      }</div>`
    : "";

  const win = (lab) => (r ? r.windows.find((w) => w.label === lab) : null);
  const settings = `
      <div class="grid3">
        <div class="field">
          <label>Horizon</label>
          <div class="row" style="gap:8px;align-items:center">
            <div class="stepper">
              <button data-action="split-horizon-dec" ${state.busy ? "disabled" : ""} aria-label="Shorter horizon">−</button>
              <span>${state.splitHorizonCount}</span>
              <button data-action="split-horizon-inc" ${state.busy ? "disabled" : ""} aria-label="Longer horizon">+</button>
            </div>
            ${horizonUnitSelect(r)}
          </div>
          ${horizonConversionLine(r)}
        </div>
        <div class="field">
          <label>Seasonal m <span class="subtle">· detected</span></label>
          <input type="text" id="splitSeasonalPeriod" value="${state.seasonalPeriod}" />
          <div class="mono-note">${
            r && r.seasonal_period_detected
              ? `${r.seasonal_period_detected} rows per cycle, detected from ${esc(r.cadence)} data. m describes the file, not a preference — override only when detection cannot see the real cycle.`
              : "cycle length in rows, detected from the date column"
          }</div>
        </div>
        ${r ? `<div class="gate-box">gate n ≥ max(5h, 3m, ${r.min_eval_points})<br>= max(${5 * r.horizon}, ${3 * r.seasonal_period}, ${r.min_eval_points}) = ${r.gate_floor}</div>` : ""}
      </div>
      ${windowSizeControls(r)}`;
  const leakage = `
        <div class="banner error">
          <div class="banner-title">Leakage rule — in force from here</div>
          <div class="dv-line">Every learned statistic is fitted on train and applied forward: means, medians, modes, skew, MAD, outlier thresholds, Box-Cox λ and shift, scalers, encoders, model parameters.</div>
          <div class="pill-row" style="margin-top:8px">
            <span class="disabled-pill">bfill()</span>
            <span class="disabled-pill">centred rolling stats</span>
            <span class="disabled-pill">forward-looking interpolation</span>
          </div>
        </div>`;
  const main = r ? `
      ${panel("Windows", `${renderSplitBar(r)}
        <div class="tw" style="margin-top:12px"><table class="dtype-table profile-table">
          <thead><tr><th>Window</th><th>Rows</th><th>Start</th><th>End</th><th>% data</th></tr></thead>
          <tbody>${windowRows}</tbody>
        </table></div>
        ${evalLine}`)}
      ${foldRows ? panel("Validation folds", foldRows) : ""}
      ${noValTest}${cvNote}` : (state.splitError ? "" : panel("", `<span class="spinner-line">computing the split…</span>`));
  const side = r ? `${panel("Checks", `<ul class="checks">
        ${checkItem(r.assertion_holds ? "done" : "bad", "Train ends before test starts", "no shuffling · test touched once")}
        ${checkItem(r.below_gate_count ? "warn" : "done", "Series above the gate", r.below_gate_count ? `${fmtNum(r.below_gate_count)} of ${fmtNum(r.n_series)} fall below` : `all ${fmtNum(r.n_series)} series`)}
        ${checkItem(r.has_validation_test ? "done" : "warn", "Test window", r.has_validation_test ? "carved" : "none — every row stays in train")}
      </ul>${purpose}`)}${leakage}` : "";
  return `
    ${pageHead({ title: "Chronological split", lede: "Train comes first, test last, never shuffled. Validation folds are cut inside train by rolling the origin forward." })}
    ${splitErrorBanner(r)}
    ${r ? kpiStrip([
      { label: "Horizon", value: `${r.horizon}`, sub: "periods ahead" },
      { label: "Train", value: win("train") ? fmtNum(win("train").rows) : "—", sub: win("train") ? `${win("train").pct}% of rows` : "" },
      { label: "Test", value: win("test") ? fmtNum(win("test").rows) : "—", sub: win("test") ? `${win("test").pct}% of rows` : "" },
      { label: "Folds", value: r.fold_plan ? `${r.fold_plan.length} × ${r.eval_size}` : "—", sub: "rolling origin" },
    ]) : ""}
    ${panel("Settings", settings)}
    ${withSide(main, side)}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-9">← Back</button>`,
      `<button class="pill dark" data-action="lock-split" ${state.busy || !r ? "disabled" : ""}>${state.busy ? "Locking…" : "Lock split →"}</button>`)}
  `;
}

// ------------------------------------------------- Phase E: step 13 — provenance
// ------------------------------------------------- Phase E: steps 13-18, one board per series
function renderSeriesPicker() {
  if (!state.seriesOptions || state.seriesOptions.length <= 1) return "";
  const current = state.seriesOptions.find((s) => s.key === state.deSeriesKey) || state.seriesOptions[0];
  return `<label class="pill" style="position:relative">
      ${esc(current.label)} · ${current.length} rows ▾
      <select data-action="de-series" style="position:absolute;inset:0;opacity:0;cursor:pointer">
        ${state.seriesOptions.map((s) => `<option value="${esc(s.key)}" ${s.key === state.deSeriesKey ? "selected" : ""}>${esc(s.label)} (${s.length})</option>`).join("")}
      </select>
    </label>`;
}

/** Drawn in place of the current screen for as long as a series switch
 *  is in flight. Names the series being loaded, because the one thing a
 *  user must never do is read the previous series' numbers as the new
 *  one's. */
function renderSeriesSwitchLoader() {
  const opt = (state.seriesOptions || []).find((o) => o.key === state.seriesSwitching);
  const label = opt ? opt.label : (state.seriesSwitching || "this series");
  return `
    <div class="card">
      <h2 class="dv" style="margin:0">Loading ${esc(label)}</h2>
      <div class="spinner-line" style="margin-top:12px">
        reloading this screen for the new series — nothing from the previous one is shown
      </div>
    </div>`;
}

function currentProvenance() {
  return (state.provenanceSeries || []).find((s) => s.key === state.deSeriesKey) || null;
}

function renderQuadrantDiagram(adi, cv2, label) {
  const ADI_T = 1.32, CV2_T = 0.49;
  const adiMax = Math.max(adi * 1.25, ADI_T * 2.2);
  const cv2Max = Math.max(cv2 * 1.25, CV2_T * 2.2);
  const xPct = Math.min(96, Math.max(4, (adi / adiMax) * 100));
  const yPct = Math.min(96, Math.max(4, (cv2 / cv2Max) * 100));
  const xThreshPct = (ADI_T / adiMax) * 100;
  const yThreshPct = (CV2_T / cv2Max) * 100;
  const cell = (name, justify, align) =>
    `<div style="display:flex;align-items:${align};justify-content:${justify};padding:4px 6px;font:10px var(--mono);${name === label ? "background:var(--blue-bg);color:var(--blue)" : "color:#999"}">${name}</div>`;
  return `
    <div style="font:10px var(--mono);color:#888">SYNTETOS-BOYLAN QUADRANTS</div>
    <div style="position:relative;width:100%;height:88px;border:1px solid #ddd;border-radius:4px;margin:3px 0 6px">
      <div style="position:absolute;inset:0;display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr">
        ${cell("Erratic", "flex-start", "flex-start")}${cell("Lumpy", "flex-end", "flex-start")}
        ${cell("Smooth", "flex-start", "flex-end")}${cell("Intermittent", "flex-end", "flex-end")}
      </div>
      <div style="position:absolute;left:${xThreshPct}%;top:0;bottom:0;border-left:1px dashed #bbb"></div>
      <div style="position:absolute;top:${100 - yThreshPct}%;left:0;right:0;border-top:1px dashed #bbb"></div>
      <div style="position:absolute;left:${xPct}%;top:${100 - yPct}%;width:8px;height:8px;margin:-4px 0 0 -4px;border-radius:50%;background:var(--blue)"></div>
    </div>
  `;
}

function stepCardIntermittency() {
  const inter = state.intermittency;
  if (!inter) return `<div class="step-card" style="grid-column:span 3"><div class="step-num">14 · INTERMITTENCY</div><span class="spinner-line">loading…</span></div>`;
  const d = inter.diagnosis;
  if (!d.applicable) {
    return `<div class="step-card" style="grid-column:span 3"><div class="step-num">14 · INTERMITTENCY</div><div class="step-headline">n/a</div><div class="mono-note">${esc(d.reason)}</div></div>`;
  }
  const adiText = d.adi_is_infinite ? "∞" : d.adi ?? "—";
  const agg = inter.aggregation_check;
  const cmp = inter.ambiguous_comparison;

  const quadrant = !d.adi_is_infinite && d.adi != null && d.cv2 != null ? renderQuadrantDiagram(d.adi, d.cv2, d.label) : "";

  const ambiguousTable = cmp
    ? `
      <div class="banner ${cmp.labels_differ ? "warn" : ""}" style="margin-top:8px">
        <div class="dv-line">Ambiguous provenance — both assumptions, side by side</div>
        <div class="dtype-table-wrap">
          <table class="dtype-table profile-table">
            <thead><tr><th>ASSUMPTION</th><th>ADI</th><th>CV²</th><th>LABEL</th></tr></thead>
            <tbody>
              <tr><td>gaps unknown</td><td>${cmp.gaps_unknown.adi ?? "—"}</td><td>${cmp.gaps_unknown.cv2 ?? "n/a"}</td><td>${esc(cmp.gaps_unknown.label || "—")}</td></tr>
              <tr><td>gaps zero</td><td>${cmp.gaps_zero.adi ?? "—"}</td><td>${cmp.gaps_zero.cv2 ?? "n/a"}</td><td>${esc(cmp.gaps_zero.label || "—")}</td></tr>
            </tbody>
          </table>
        </div>
        <div class="mono-note">zero_pct ${(cmp.zero_pct_gap * 100).toFixed(0)}pt gap between assumptions${cmp.labels_differ ? " — classifications differ, confirmation required before automatic model-family selection." : "."}</div>
      </div>`
    : "";

  const aggBlock = agg && agg.performed
    ? `<div class="mono-note" style="margin-top:6px">Aggregation check — at ${esc(agg.to_label)}: ADI ${agg.before.adi} → ${agg.after.adi}${agg.substantially_improved ? " · substantial drop ✓" : ""} (candidate only if the planning horizon also supports it)</div>`
    : "";

  return `
    <div class="step-card" style="grid-column:span 3">
      <div class="title-row">
        <div class="step-num">14 · INTERMITTENCY DIAGNOSIS</div>
        <span class="subtle">train only · label, not a route</span>
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap">
        <div style="flex:0 0 220px">${quadrant}</div>
        <div style="flex:1;min-width:160px">
          <div class="step-headline">${esc(d.label || "no label")}</div>
          <div class="mono-note">n_obs ${d.n_obs} · non_zero ${d.n_nonzero}</div>
          <div class="mono-note">ADI ${adiText} · CV² ${d.cv2 ?? "n/a — NaN, not inf"}</div>
          <div class="mono-note">observed_frac ${d.observed_frac}${d.low_confidence ? " < 0.90 → low confidence" : ""}</div>
          <div class="subtle" style="margin-top:4px">step 20's eligibility gate owns the label → model mapping — this step emits the label only</div>
        </div>
      </div>
      ${ambiguousTable}
      ${aggBlock}
    </div>`;
}

const TARGET_SITUATION_ROWS = [
  ["Intermittent series", "do not convert unknown → 0"],
  ["Short gap, interp valid", "interpolate(method='time')"],
  ["Long outage", "keep NaN, flag the interval"],
  ["Seasonal gap, estimate justified", "seasonal interp or model-based"],
  ["Ambiguous", "surface to user — never silent"],
];

function stepCardMissingness() {
  const mo = state.missingObservations;
  if (!mo) return `<div class="step-card red" style="grid-column:span 3"><div class="step-num">15 · MISSINGNESS</div><span class="spinner-line">loading…</span></div>`;
  const hasGaps = mo.target_plan.runs.length > 0;
  const headline = mo.target_plan.is_intermittent
    ? "intermittent → NaN kept"
    : hasGaps
      ? "target: NaN kept"
      : "target: fully observed";

  const situationRows = TARGET_SITUATION_ROWS
    .map(([sit, def]) => `<tr><td>${esc(sit)}</td><td>${esc(def)}</td></tr>`)
    .join("");

  const featureRows = mo.feature_plans
    .map(
      (f) => `
      <tr>
        <td>${esc(f.column)}</td>
        <td>${esc(f.kind)}</td>
        <td>${f.missing_pct}%</td>
        <td>${imputationStrategyPills(mo.series_key, f)}</td>
        <td class="mono-note">${esc(f.reason)}${f.missingness_indicator_recommended ? " · indicator" : ""}${
          f.chosen ? `<br><span class="subtle">overridden — recommendation was <b>${esc(IMPUTATION_LABELS[f.recommended] || f.recommended)}</b></span>` : ""
        }</td>
      </tr>`
    )
    .join("");

  return `
    <div class="step-card ${hasGaps ? "red" : ""}" style="grid-column:span 3">
      <div class="step-num">15 · REMAINING MISSING OBSERVATIONS</div>
      <div class="step-headline">${esc(headline)} <span class="subtle" style="font-weight:normal">— mean/median disabled on the target</span></div>
      <div class="mono-note">They pull the series toward its own average and destroy the autocorrelation ARIMA/ETS exist to model. SARIMAX and Prophet tolerate NaN natively.</div>
      <div class="dtype-table-wrap">
        <table class="dtype-table profile-table">
          <thead><tr><th>SITUATION</th><th>DEFAULT · configurable</th></tr></thead>
          <tbody>${situationRows}</tbody>
        </table>
      </div>
      ${mo.feature_plans.length ? `
        <div class="dv-line" style="margin-top:8px">Features — fit on train only</div>
        <div class="dtype-table-wrap">
          <table class="dtype-table profile-table">
            <thead><tr><th>FEATURE</th><th>KIND</th><th>MISSING</th><th>DEFAULT</th><th>REASON</th></tr></thead>
            <tbody>${featureRows}</tbody>
          </table>
        </div>` : `<div class="mono-note" style="margin-top:6px">No regressor columns.</div>`}
    </div>`;
}

const IMPUTATION_LABELS = {
  mean: "mean",
  median: "median",
  zero: "zero",
  mode: "mode",
  unknown_category: "unknown",
  false_default: "False",
  ffill_in_group: "ffill",
  retain_nat: "keep NaT",
  leave_missing: "leave missing",
  user_decision: "needs a decision",
};

function imputationStrategyPills(seriesKey, plan) {
  // `in_force` is what the fitters will actually use: the user's pick when
  // there is one, the planner's recommendation otherwise. Clicking the
  // active pill clears the override rather than re-recording it, so there
  // is always a way back to the recommendation.
  const opts = plan.options || [];
  if (!opts.length) return esc(plan.in_force || plan.strategy);
  return opts
    .map((o) => {
      const active = (plan.in_force || plan.strategy) === o;
      const rec = plan.recommended === o;
      return `<span class="pill small ${active ? "dark" : ""}" data-action="imputation-strategy" data-series="${esc(seriesKey)}" data-column="${esc(plan.column)}" data-strategy="${esc(o)}" ${state.busy ? "disabled" : ""} title="${rec ? "recommended" : ""}">${esc(IMPUTATION_LABELS[o] || o)}${rec ? " ·" : ""}</span>`;
    })
    .join(" ");
}

const OUTLIER_TREATMENT_LABELS = {
  holiday_regressor: "holiday regressor",
  keep_as_is: "keep as-is",
  winsorize: "winsorise 1/99",
};

function outlierTreatmentPills(seriesKey, column, date, current) {
  return ["holiday_regressor", "keep_as_is", "winsorize"]
    .map(
      (t) =>
        `<span class="pill small ${current === t ? "dark" : ""}" data-action="outlier-treatment" data-series="${esc(seriesKey)}" data-column="${esc(column)}" data-date="${esc(date)}" data-treatment="${t}" ${state.busy ? "disabled" : ""}>${esc(OUTLIER_TREATMENT_LABELS[t])}</span>`
    )
    .join("");
}

function outlierSelectedSet(column) {
  if (!state.outlierSelected[column]) state.outlierSelected[column] = new Set();
  return state.outlierSelected[column];
}

function renderOutlierColumnDetail(c, seriesKey) {
  const selected = outlierSelectedSet(c.column);
  if (!c.points.length) {
    return `<div class="mono-note">${c.resolved_count ? `${c.resolved_count} previously winsorised point${c.resolved_count === 1 ? "" : "s"} no longer flagged.` : c.note ? esc(c.note) : "No points flagged in train."}</div>`;
  }
  const pointRows = c.points
    .map(
      (p) => `
      <tr>
        <td><input type="checkbox" data-action="outlier-toggle-point" data-column="${esc(c.column)}" data-date="${esc(p.date)}" ${selected.has(p.date) ? "checked" : ""}></td>
        <td>${esc(p.date || "—")}</td>
        <td>${p.value}</td>
        <td>${p.robust_z}</td>
        <td><div class="pill-row">${outlierTreatmentPills(seriesKey, c.column, p.date, p.treatment)}</div></td>
      </tr>`
    )
    .join("");
  const bulkBar = selected.size
    ? `<div class="pill-row" style="margin-top:6px;align-items:center">
        <span class="subtle">${selected.size} selected →</span>
        ${["holiday_regressor", "keep_as_is", "winsorize"]
          .map(
            (t) =>
              `<span class="pill small" data-action="outlier-bulk-treatment" data-column="${esc(c.column)}" data-treatment="${t}" ${state.busy ? "disabled" : ""}>${esc(OUTLIER_TREATMENT_LABELS[t])} (all)</span>`
          )
          .join("")}
      </div>`
    : "";
  return `
    <div class="dtype-table-wrap">
      <table class="dtype-table profile-table">
        <thead><tr><th></th><th>DATE</th><th>VALUE</th><th>ROBUST Z</th><th>TREATMENT</th></tr></thead>
        <tbody>${pointRows}</tbody>
      </table>
    </div>
    ${bulkBar}`;
}

function stepCardOutliers() {
  const o = state.outliers;
  if (!o) return `<div class="step-card" style="grid-column:span 3"><div class="step-num">16 · OUTLIERS</div><span class="spinner-line">loading…</span></div>`;
  const seriesKey = state.deSeriesKey || "";
  const totalFlagged = o.columns.reduce((sum, c) => sum + c.flagged_count, 0);
  const totalResolved = o.columns.reduce((sum, c) => sum + c.resolved_count, 0);

  const rows = o.columns
    .map((c) => {
      const expanded = state.outlierExpandedColumn === c.column;
      const row = `
        <tr data-action="outlier-toggle-column" data-column="${esc(c.column)}" style="cursor:pointer">
          <td>${expanded ? "▾" : "▸"} ${esc(c.column)}${c.role === "target" ? ' <span class="subtle">target</span>' : ""}</td>
          <td>${c.flagged_count}${c.resolved_count ? ` · ${c.resolved_count} resolved` : ""}</td>
          <td>${c.flagged_count ? c.max_abs_z : "—"}</td>
        </tr>`;
      const detail = expanded ? `<tr><td colspan="3">${renderOutlierColumnDetail(c, seriesKey)}</td></tr>` : "";
      return row + detail;
    })
    .join("");

  return `
    <div class="step-card" style="grid-column:span 3">
      <div class="title-row">
        <div class="step-num">16 · OUTLIER DETECTION — flag, don't delete</div>
        <span class="mono-note">|z| &gt; 4 standard · |z| &gt; 6 intermittent target · median/MAD from train</span>
      </div>
      <div class="step-headline">${totalFlagged} flagged across ${o.columns.length} column${o.columns.length === 1 ? "" : "s"}${totalResolved ? ` · ${totalResolved} resolved` : ""}</div>
      <div class="dtype-table-wrap">
        <table class="dtype-table profile-table">
          <thead><tr><th>COLUMN</th><th>FLAGGED</th><th>MAX |Z|</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="mono-note">Click a column to review its points. A flag is not an error — for a known recurring event pick "holiday regressor"; "winsorise 1/99" is for a confirmed data-entry error only, and clips the value (to that column's train 1st/99th percentile) for every step below once applied.</div>
    </div>`;
}

/** Six decimals of a p-value is noise; three is the claim. */
function fmtP(p) {
  if (p === null || p === undefined) return "—";
  if (p < 0.001) return "&lt; 0.001";
  return String(Number(p.toFixed(3)));
}

function renderBlockVarianceChart(bt, title, sub) {
  if (!bt || !bt.block_means || bt.block_means.length < 2) return "";
  const xs = bt.block_means, ys = bt.block_stds;
  const pts = xs.map((x, i) => [x, ys[i]]);
  const fit = olsFit(xs, ys);
  const svg = scatterChart({
    points: pts,
    fit,
    height: 210,
    xTitle: "block mean",
    yTitle: "block sd",
    color: "var(--series-1)",
  });
  if (!svg) return "";
  // The sentence used to read "spread rises with level" off the sign of
  // the slope alone, so a slope of 0.0029 at p 0.73 -- six blocks whose
  // standard deviations are flat while their means climb 40% -- asserted
  // the very finding the test had just failed to find. The p value sat
  // next to it, contradicting it.
  const dir = bt.slope > 0 ? "rises with" : bt.slope < 0 ? "falls with" : "is flat against";
  const reading = bt.significant_positive
    ? `spread ${dir} level (p ${fmtP(bt.p_value)}), which is what a variance transform is there to flatten`
    : `p ${fmtP(bt.p_value)} — that slope is not distinguishable from flat, so there is no `
      + `level-dependent spread here to flatten`;
  return chartCard({
    title: title || "Spread against level",
    sub: sub || `${bt.n_blocks} blocks of equal length, in order`,
    svg,
    note: `Each dot is one block of the train rows: its mean on the x axis, its standard deviation on the y. `
      + `The dashed line is the fitted slope, <b>${bt.slope}</b> — ${reading}.`,
  });
}

const TRANSFORM_MODE_LABELS = { auto: "auto", on: "on", off: "off" };
const TRANSFORM_MODE_HINTS = {
  auto: "apply when the block test accepts it",
  on: "apply wherever it is mathematically possible",
  off: "keep every model on the original scale",
};

function transformModePills(v) {
  const modes = v.transform_modes || ["auto", "on", "off"];
  return modes
    .map(
      (mo) =>
        `<span class="pill small ${v.transform_mode === mo ? "dark" : ""}" data-action="transform-mode" data-mode="${esc(mo)}" ${state.busy ? "disabled" : ""} title="${esc(TRANSFORM_MODE_HINTS[mo] || "")}">${esc(TRANSFORM_MODE_LABELS[mo] || mo)}</span>`
    )
    .join(" ");
}

function transformAppliedLine(v) {
  // The screen used to describe a transform nothing applied. Say plainly
  // which of the two this is.
  if (v.will_be_applied) {
    const spec = v.accepted ? v.transform : v.forced_spec;
    const how = v.transform_mode === "on" && !v.accepted ? " (forced — the block test did not accept it)" : "";
    // Box-Cox at λ=1 is y-1: a shift the inverse undoes exactly, so the
    // model sees the same shape it would have seen untransformed. Saying
    // only "APPLIED" there invites the reader to believe something
    // happened to the data.
    const identity = spec && spec.kind === "boxcox" && Number(spec.lam) === 1
      ? ` — λ=1 is Box-Cox's identity, so the shape the models see is unchanged`
      : "";
    return `<div class="mono-note ok">APPLIED: ${esc(spec ? spec.kind : "transform")}${
      spec && spec.lam !== null && spec.lam !== undefined ? ` λ=${spec.lam}` : ""
    }${how}${identity} · refit per fold on that fold's train rows</div>`;
  }
  if (v.transform_mode === "off") return `<div class="mono-note">NOT APPLIED: mode is off — every model stays on the original scale.</div>`;
  if (v.transform_mode === "on" && !v.forced_spec) {
    return `<div class="mono-note">NOT APPLIED: the series has negative values, where log/Box-Cox are undefined.</div>`;
  }
  return `<div class="mono-note">NOT APPLIED: the block test found no improvement worth making. Pick <b>on</b> to force it.</div>`;
}

function stepCardVariance() {
  const v = state.varianceResult;
  if (!v) return `<div class="step-card"><div class="step-num">17 · VARIANCE</div><span class="spinner-line">loading…</span></div>`;
  if (!v.applicable) {
    return `
      <div class="step-card">
        <div class="step-num">17 · VARIANCE</div>
        <div class="step-headline">transform = None</div>
        <div class="mono-note">Skipped: intermittent. A positive block slope here is a Bernoulli mixture artefact, not level dependence — the model family (Croston/SBA/TSB) handles the occurrence process instead.</div>
        <div class="dv-line" style="margin-top:8px">MODE</div>
        <div>${transformModePills(v)}</div>
        ${transformAppliedLine(v)}
      </div>`;
  }
  const bt = v.block_test_before;
  return `
    <div class="step-card">
      <div class="step-num">17 · VARIANCE</div>
      ${bt ? renderBlockVarianceChart(bt) : `<div class="mono-note">not enough train data for the block test</div>`}
      ${v.accepted && v.block_test_after
        ? renderBlockVarianceChart(v.block_test_after, "After the transform", `slope ${bt.slope} → ${v.block_test_after.slope}`)
        : ""}
      <div class="step-headline" style="margin-top:2px">transform = ${v.accepted ? esc(v.transform.kind) : "None"}</div>
      <div class="dv-line" style="margin-top:8px">MODE</div>
      <div>${transformModePills(v)}</div>
      ${transformAppliedLine(v)}
    </div>`;
}

/**
 * Amplitude per block, against what a purely multiplicative series would
 * have drawn.
 *
 * The note used to read "flat means additive, climbing means
 * multiplicative", which is only true at the two extremes. A real series
 * usually lands between them: this one's amplitude grows 11% while its
 * level grows 32%, so it climbs *and* is additive by the rule the verdict
 * actually uses — leaving the chart looking like it contradicts the
 * headline under it. Drawing the multiplicative counterfactual makes the
 * comparison the tool made visible instead of implied.
 */
function renderSeasonalityChart(blocks, result) {
  if (!blocks || blocks.length < 2) return "";
  const first = blocks[0];
  const proportional = blocks.map((b, i) =>
    [i, first.level ? first.amplitude * (b.level / first.level) : null]);
  const svg = lineChart({
    series: [
      { points: blocks.map((b, i) => [i, b.amplitude]), color: "var(--series-1)", label: "measured", width: 2.5 },
      { points: proportional, color: "var(--series-2)", label: "if multiplicative", width: 1.5 },
    ],
    labels: blocks.map((_, i) => i + 1),
    xFormat: (i) => `block ${i}`,
    height: 190,
    yTitle: "seasonal amplitude",
    hover: true,
  });
  const spread = result && result.absolute_cv != null && result.ratio_cv != null
    ? `The verdict is whichever view holds steadier across the blocks: the amplitude itself
       (spread ${esc(String(result.absolute_cv))}) or amplitude ÷ level
       (spread ${esc(String(result.ratio_cv))}) — here ${result.absolute_cv <= result.ratio_cv
         ? "the amplitude" : "the ratio"}, so <b>${esc(result.mode)}</b>.`
    : "";
  return chartCard({
    title: "Seasonal amplitude over time",
    sub: `${blocks.length} blocks of equal length, in order`,
    svg,
    legend: chartLegend([
      { color: "var(--series-1)", label: "measured amplitude" },
      { color: "var(--series-2)", label: "if the swing scaled with the level" },
    ]),
    note: "A flat measured line is purely additive; a line lying on the orange one is purely "
      + `multiplicative. Most series sit between the two. ${spread}`,
  });
}

function stepCardSeasonality() {
  const s = state.seasonalityResult;
  if (!s) return `<div class="step-card"><div class="step-num">18 · SEASONALITY</div><span class="spinner-line">loading…</span></div>`;
  if (!s.applicable) {
    return `<div class="step-card"><div class="step-num">18 · SEASONALITY</div><div class="step-headline">n/a</div><div class="mono-note">${esc(s.reason)}</div></div>`;
  }
  return `
    <div class="step-card">
      <div class="step-num">18 · SEASONALITY</div>
      ${renderSeasonalityChart(s.blocks, s)}
      <div class="mono-note">amplitude/level: ${s.blocks.map((b) => b.amplitude_ratio).join(" · ")}</div>
      <div class="step-headline" style="margin-top:2px">${esc(s.mode)} · ${esc(s.strength)}</div>
      <div class="subtle">assessed directly from block amplitude — each block detrended first, so the
        swing is seasonality rather than the trend the cycle happens to cover — never from the σ–μ slope</div>
      ${s.strength === "weak" ? `<div class="mono-note">At this amplitude (mean ${esc(
        (s.blocks.reduce((a, b) => a + b.amplitude_ratio, 0) / Math.max(1, s.blocks.length)).toFixed(3))} of level)
        the additive/multiplicative distinction describes very little: both readings fit a swing this small.</div>` : ""}
    </div>`;
}

function computeNeedCount() {
  const p = currentProvenance();
  if (!p || p.missing === 0) return 0;
  return (state.provenanceDecisions[p.key] ?? p.decision) === "ambiguous" ? 1 : 0;
}

// ------------------------------------------------- Phase E: step 13 — provenance overview
function renderScreen11() {
  if (!state.provenanceSeries) {
    return `<div class="card">${phaseBreadcrumb("E")}<span class="spinner-line">checking what missing target values mean…</span></div>`;
  }
  const withMissing = state.provenanceSeries.filter((s) => s.missing > 0);
  const byDecision = { structural_zero: [], recording_outage: [], ambiguous: [] };
  for (const s of withMissing) {
    const d = state.provenanceDecisions[s.key] ?? s.decision;
    (byDecision[d] || byDecision.ambiguous).push(s);
  }

  const categoryCard = (key, pillLabel, title, exampleFn) => {
    const list = byDecision[key];
    const cls = key === "ambiguous" && list.length ? "warn" : "";
    const example = list[0];
    return `
      <div class="banner ${cls}" style="display:flex;gap:12px;align-items:flex-start">
        <span class="pill small" style="flex-shrink:0">${esc(pillLabel)}</span>
        <div>
          <div class="dv-line">${esc(title)}</div>
          <div class="mono-note">${fmtNum(list.length)} series${example ? " · " + esc(exampleFn(example)) : ""}</div>
        </div>
      </div>`;
  };

  const outstanding = byDecision.ambiguous.length;

  const example = `
        <div class="banner error">
          <div class="banner-title">Why this comes first — spare part, demand on 10 of 365 days</div>
          <div class="grid3" style="grid-template-columns:1fr 1fr">
            <div class="mini-panel">
              <div class="k">355 gaps unknown</div>
              <div class="dv-line">10 observed, all non-zero</div>
              <div class="mono-note">ADI 1.0 → Smooth → ETS</div>
              <div class="mono-note">forecasts an average order every day</div>
            </div>
            <div class="mini-panel">
              <div class="k">355 gaps zero</div>
              <div class="dv-line">10 events in 365 periods</div>
              <div class="mono-note">ADI 36.5 → Lumpy → TSB</div>
              <div class="mono-note">forecasts a demand rate</div>
            </div>
          </div>
          <div class="dv-line" style="margin-top:8px">Same file, opposite answer. The wrong path fits without error and returns plausible numbers.</div>
        </div>`;
  const main = withMissing.length ? `
      ${panel("How missing values are read", `<div style="display:flex;flex-direction:column;gap:8px">
          ${categoryCard("structural_zero", "fill 0", "Structural zero — periods exist in the source with no demand", (s) => `e.g. ${s.key || "series"}, zero_pct ${s.zero_pct_if_zero}%`)}
          ${categoryCard("recording_outage", "keep NaN", "Recording outage — the system was down, demand unknown", (s) => `e.g. ${s.key || "series"}`)}
          ${categoryCard("ambiguous", "ambiguous", "Provenance unknown — default NaN, both assumptions evaluated in step 14", (s) => `needs your confirmation`)}
        </div>`)}
      ${renderProvenanceTable(withMissing)}` : panel("", `<div class="note-box">No missing target values in any series — nothing to classify.</div>`);
  return `
    ${pageHead({ title: "What does a missing target mean?",
      lede: "A date the calendar added is not automatically a zero. Whether a gap is a real zero or an outage is decided by where the data came from.",
      actions: `<span class="tag">provenance · no leakage risk</span>` })}
    ${kpiStrip([
      { label: "Series with gaps", value: fmtNum(withMissing.length) },
      { label: "Structural zero", value: fmtNum(byDecision.structural_zero.length) },
      { label: "Recording outage", value: fmtNum(byDecision.recording_outage.length) },
      { label: "Awaiting you", value: fmtNum(outstanding), tone: outstanding ? "warn" : "good" },
    ])}
    ${withSide(main, withMissing.length ? example : "")}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-10">← Back</button>`,
      `<button class="pill dark" data-action="apply-provenance" ${state.busy ? "disabled" : ""}>${state.busy ? "Applying…" : "Apply semantics →"}</button>`,
      `${outstanding} series awaiting confirmation`)}
  `;
}

/**
 * Step 13 as a flat table — the one screen here with NO open control.
 *
 * Every other screen expands a row because a series has a whole screen
 * behind it. Provenance has exactly one decision per series, so the two
 * pills sit in the row itself; an expander would be a click to reach a
 * single button.
 *
 * The bulk setters exist because twenty rows of the same answer is the
 * common case, and clicking it twenty times is not a decision, it is
 * data entry.
 */
function renderProvenanceTable(withMissing) {
  const rows = withMissing.map((s) => {
    const decision = state.provenanceDecisions[s.key] ?? s.decision;
    const pill = (value, label) =>
      `<span class="pill small ${decision === value ? "dark" : ""}"
             data-action="provenance-decision" data-key="${esc(s.key)}" data-decision="${value}">${label}</span>`;
    return `
      <tr>
        <td><b>${esc(s.key || "(single series)")}</b></td>
        <td class="mono-note">${fmtNum(s.missing)}</td>
        <td class="mono-note">${s.zero_pct_if_zero != null ? s.zero_pct_if_zero + "%" : "—"}</td>
        <td>${decision === "ambiguous"
          ? `<span class="pill small amber">needs an answer</span>`
          : `<span class="mono-note">${esc(String(decision).replace(/_/g, " "))}</span>`}</td>
        <td><div class="pill-row">${pill("structural_zero", "Structural zero")}${pill("recording_outage", "Not recorded")}</div></td>
      </tr>`;
  }).join("");

  return `
    <div class="elig-table-wrap" style="margin-top:12px">
      <table class="elig-table">
        <thead><tr>
          <th style="width:200px">Series</th>
          <th style="width:110px">Missing</th>
          <th style="width:110px" title="What the zero share would be if the gaps were filled with 0.">Zero %</th>
          <th style="width:170px">Current</th>
          <th>Decision</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div class="pill-row" style="margin-top:10px">
      <span class="pill small" data-action="provenance-all" data-decision="structural_zero">Set every undecided series to structural zero</span>
      <span class="pill small" data-action="provenance-all" data-decision="recording_outage">…to not recorded</span>
      <span class="subtle">bulk setters — twenty rows of the same answer is the common case</span>
    </div>`;
}

// Steps 13-18 used to share one board. Each card was already
// self-contained, so the split is a routing change rather than a rewrite:
// the same function renders the same markup, one per screen, with the
// series context and the leakage reminder carried across all six.
/**
 * The series table that replaced the dropdown.
 *
 * One row per series, with an `open` control that expands into THAT
 * series' full existing screen. Written once and shared by every screen
 * that used to carry a picker, because the alternative -- each screen
 * growing its own table -- is how twelve screens end up with twelve
 * slightly different ideas of what a series row looks like.
 *
 * The panel is rendered lazily by `renderPanel(row)`, so a screen pays
 * only for the series actually open. A row may set `openable: false`
 * (nothing to show) or `note` (a reason, shown instead of the control).
 */
function renderSeriesTable({ headers, rows, openKey, renderPanel, action = "series-open",
                             checkbox = null, footNote = "", title = "", forward = "",
                             unit = "series", labelFor = null }) {
  const body = rows.map((r) => {
    const open = r.key === openKey;
    // A column declared `wrap` holds prose rather than a value, so its
    // cells opt out of the table-wide nowrap.
    const cells = r.cells.map((c, i) => `<td${headers[i] && headers[i].wrap
      ? ' style="white-space:normal"' : ""}>${c}</td>`).join("");
    const tick = checkbox
      ? `<td>${r.tickable === false
          ? `<span class="mono-note">—</span>`
          : `<input type="checkbox" ${r.checked ? "checked" : ""}
                data-action="${checkbox.action}" data-series="${esc(r.key)}"
                aria-label="${esc(checkbox.label(r))}">`}</td>`
      : "";
    // A row with nothing to open explains itself instead. That sentence
    // can be longer than the `open` pill the column is sized for, and the
    // column is nowrap like the rest, so it has to opt out -- one such
    // note pushed the whole table 120px past its wrapper.
    const control = r.openable === false
      ? (r.note ? `<span class="mono-note">${esc(r.note)}</span>` : "")
      : `<span class="pill small" data-action="${action}" data-series="${esc(r.key)}">open</span>`;
    const controlCell = r.openable === false && r.note
      ? `<td style="text-align:right;white-space:normal">${control}</td>`
      : `<td style="text-align:right">${control}</td>`;
    return `
      <tbody class="${open ? "series-open" : ""}">
        <tr>${tick}${cells}${controlCell}</tr>
      </tbody>`;
  }).join("");

  const openRow = rows.find((r) => r.key === openKey);
  return `
    <div class="elig-table-wrap" style="margin-top:10px">
      <table class="elig-table series-table">
        <thead><tr>
          ${checkbox ? `<th style="width:56px">${esc(checkbox.head)}</th>` : ""}
          ${headers.map((h) => `<th${h.width ? ` style="width:${h.width}"` : ""}${h.title ? ` title="${esc(h.title)}"` : ""}>${esc(h.label)}</th>`).join("")}
          <th style="width:110px"></th>
        </tr></thead>
        ${body}
      </table>
    </div>
    ${footNote ? `<div class="mono-note" style="margin-top:6px">${footNote}</div>` : ""}
    ${openRow ? renderSeriesModal({ row: openRow, rows, renderPanel, action, title, forward, unit, labelFor }) : ""}`;
}

/**
 * The opened series, as a dialog over a blurred page.
 *
 * It replaced an inline expansion for two reasons. The panel is a whole
 * screen -- a split bar, charts, decision tables -- so expanding one
 * pushed every other series out of view and lost the comparison the
 * table exists for. And a dialog can carry its own stepper, so twenty
 * series can be walked without closing and reopening once per series.
 *
 * The row stays highlighted behind the blur, so which series is open is
 * never in doubt.
 */
function renderSeriesModal({ row, rows, renderPanel, action, title, forward = "",
                             unit = "series", labelFor = null }) {
  const openable = rows.filter((r) => r.openable !== false);
  const i = openable.findIndex((r) => r.key === row.key);
  const prev = i > 0 ? openable[i - 1] : null;
  const next = i >= 0 && i < openable.length - 1 ? openable[i + 1] : null;
  // A row is not always a series: the pooled tables key theirs on a
  // booster, and `seriesLabelFor` would print the raw variant.
  const label = labelFor ? labelFor(row) : seriesLabelFor(row.key);
  return `
    <div class="modal-scrim" data-action="modal-scrim">
      <div class="modal" role="dialog" aria-modal="true" aria-label="${esc(title || "Series")} — ${esc(label)}">
        <div class="modal-head">
          <div>
            <h2>${esc(title || "Series")} — ${esc(label)}</h2>
            <div class="mono-note">${esc(unit)} ${i + 1} of ${openable.length}</div>
          </div>
          <button class="pill" data-action="modal-close" aria-label="Close">Close ✕</button>
        </div>
        <div class="modal-body">${renderPanel(row)}</div>
        <div class="modal-foot">
          <span class="mono-note">Esc, or a click outside, closes this.</span>
          <div class="modal-foot-actions">
            <button class="pill" data-action="${action}" data-series="${prev ? esc(prev.key) : ""}" ${prev ? "" : "disabled"}>← previous ${esc(unit)}</button>
            <button class="pill" data-action="${action}" data-series="${next ? esc(next.key) : ""}" ${next ? "" : "disabled"}>next ${esc(unit)} →</button>
            ${forward ? `<span class="modal-foot-sep"></span>${forward}` : ""}
          </div>
        </div>
      </div>
    </div>`;
}

/** A series' human label, for a dialog title. Falls back to the key,
 *  which is what the pooled sentinel and a single-series file give. */
function seriesLabelFor(key) {
  if (key === ALL_SERIES) return "all series (pooled)";
  // A pooled row is a booster, not a series, and it reaches the same
  // dialog machinery -- so the title has to be able to name one.
  if (key && key.startsWith(POOLED_ROW)) {
    const v = key.slice(POOLED_ROW.length);
    const m = (((state.fitAll || {}).pooled_models) || []).find((x) => x.variant === v);
    return `Pooled · ${(m && m.label) || v}`;
  }
  const found = (state.seriesOptions || []).find((o) => o.key === key);
  return (found && found.label) || key || "(single series)";
}

/**
 * True when this file is a panel, i.e. the table is worth drawing at all.
 *
 * A single-series file keeps its screen exactly as it was -- no `open`,
 * no dialog, the content straight on the page. This was briefly relaxed
 * to "always", to put the dialog in front of every file alike, and the
 * user asked for the old screen back: on one series the table is a row
 * and a click to reach the only thing there is, and the dialog is a
 * second click to leave it again.
 */
function isPanel() {
  return (state.seriesOptions || []).length > 1;
}

/** Whether the loaded profile scope is the one this row is asking for.
 *  Pooled is its own scope; every other row names a series. */
function scopeIsRow(scope, key) {
  return key === ALL_SERIES ? !!scope.pooled : scope.series_key === key;
}

/**
 * The series currently open on a given screen, or null for none.
 *
 * Kept per screen, so opening a series at step 16 does not silently
 * decide what is open at step 28.
 *
 * A screen opens with NOTHING open. While `open` expanded the row inline
 * this defaulted to the globally-selected series, because the panel was
 * the screen and an empty one would have looked broken. Now that `open`
 * raises a dialog, that default put a dialog over the table the moment
 * you arrived -- the table was unreachable until you dismissed a dialog
 * you had not asked for. So: land on the table, choose a row, get a
 * dialog. A screen that genuinely wants one open on arrival sets
 * `state.openSeries[screen]` itself, as step 8 does.
 */
function openSeriesFor(screen) {
  const stored = state.openSeries[screen];
  return stored === undefined ? null : stored;
}

// Step 13 is NOT here, and that is the point. Provenance had two
// screens: `renderScreen11`, where the decision is actually made, and a
// row in this table that asked the same question again. Two screens
// numbered 13, one of which could disagree with the other -- which is
// exactly what happened: a series with nothing missing read "needs an
// answer" in the table while the decision screen did not even list it.
// The table now starts at 14 and `renderScreen11` is step 13.
const PREPARE_STEPS = [
  { screen: 23, n: 14, title: "Intermittency",        card: () => stepCardIntermittency() },
  { screen: 24, n: 15, title: "Missing observations", card: () => stepCardMissingness() },
  { screen: 25, n: 16, title: "Outliers",             card: () => stepCardOutliers() },
  { screen: 26, n: 17, title: "Variance",             card: () => stepCardVariance() },
  { screen: 27, n: 18, title: "Seasonality",          card: () => stepCardSeasonality() },
];

/** One series' body for a prepare step: the split bar, the step's own
 *  card, and any cross-step callout. Identical whether it is drawn on
 *  its own (single series) or inside an opened table row -- the table
 *  must never be a different, thinner version of the screen. */
function prepareStepBody(step, combinedCallout) {
  return `
      ${state.splitResult ? `<div class="op-subpanel">${renderSplitBar(state.splitResult)}
        <div class="mono-note" style="margin-top:6px">Every statistic on this screen is fitted on train only and applied forward.</div>
      </div>` : ""}

      <div style="margin-top:var(--s4)">${step.card()}</div>
      ${combinedCallout}
`;
}

/** What a prepare step says about one series at ROW depth. The numbers
 *  come from `/diagnostics/summary`, which reuses the same functions the
 *  per-series endpoints do, so a row and the panel it opens into cannot
 *  disagree. */
function prepareRowCells(step, row) {
  const num = (v, dp) => (v == null ? "—" : Number(v).toFixed(dp));
  const tag = (text, tone) =>
    `<span class="pill small ${tone === "warn" ? "amber" : tone === "bad" ? "on-red" : ""}">${esc(text)}</span>`;
  if (row.error) return [tag("unavailable", "bad"), `<span class="mono-note">${esc(row.error)}</span>`, "—"];

  if (step.n === 14) {
    const i = row.intermittency || {};
    return [
      tag(i.label || "—", i.label === "Smooth" ? "ok" : "warn"),
      `<span class="mono-note">ADI ${num(i.adi, 2)} · CV² ${num(i.cv2, 2)}</span>`,
      `<span class="mono-note">${i.low_confidence ? "low confidence — few observations" : "observed " + num(100 * (i.observed_frac || 0), 0) + "%"}</span>`,
    ];
  }
  if (step.n === 15) {
    const m = row.missing_observations || {};
    const open = (m.columns || 0) - (m.answered || 0);
    return [
      tag(m.columns ? `${m.columns} column${m.columns === 1 ? "" : "s"}` : "no regressors", "ok"),
      `<span class="mono-note">target ${num(m.target_missing_pct, 1)}% missing</span>`,
      open > 0
        ? `<span class="mono-note" style="color:var(--critical-ink)">${m.answered} of ${m.columns} overridden</span>`
        : `<span class="mono-note">defaults in force</span>`,
    ];
  }
  if (step.n === 16) {
    const o = row.outliers || {};
    return [
      tag(o.flagged ? `${o.flagged} flagged` : "none flagged", o.flagged ? "warn" : "ok"),
      `<span class="mono-note">${o.flagged ? "max |z| " + num(o.max_abs_z, 1) : "nothing beyond the whiskers"}</span>`,
      o.flagged
        ? `<span class="mono-note"${o.resolved < o.flagged ? ' style="color:var(--critical-ink)"' : ""}>${o.resolved} of ${o.flagged} reviewed</span>`
        : `<span class="mono-note">—</span>`,
    ];
  }
  if (step.n === 17) {
    const v = row.variance || {};
    return [
      tag(!v.applicable ? "skipped" : v.accepted ? "transform applied" : "left as is",
          v.accepted ? "warn" : "ok"),
      `<span class="mono-note">${v.applicable ? "slope " + num(v.slope, 3) : esc(v.skip_reason || "not applicable")}</span>`,
      `<span class="mono-note">${v.transform ? esc(v.transform) : "original scale"}</span>`,
    ];
  }
  const sz = row.seasonality || {};
  return [
    tag(sz.applicable ? (sz.strength || "—") : "not applicable",
        sz.strength === "strong" ? "ok" : "warn"),
    `<span class="mono-note">${sz.applicable ? "amplitude CV " + num(sz.absolute_cv, 2) : esc(sz.reason || "—")}</span>`,
    `<span class="mono-note">${sz.mode ? esc(sz.mode) : "—"}</span>`,
  ];
}

/** The prepare step as a table: one row per series, open for the whole
 *  screen. Opening a row loads that series' diagnostics, which is the
 *  same request the dropdown used to make -- the difference is that the
 *  other nineteen series stay on screen while it happens. */
function renderPrepareTable(step, combinedCallout, forward = "") {
  const summary = state.diagnosticsSummary;
  if (!summary) return `<div class="op-subpanel"><span class="spinner-line">reading every series…</span></div>`;
  const openKey = openSeriesFor(state.screen);
  const rows = summary.map((row) => ({
    key: row.series_key,
    cells: [`<b>${esc(row.label)}</b>`, ...prepareRowCells(step, row)],
    openable: !row.error,
    note: row.error ? "unavailable" : "",
  }));
  return renderSeriesTable({
    headers: [
      { label: "Series", width: "190px" },
      { label: "Diagnosis", width: "180px" },
      { label: "Key figure", width: "200px" },
      { label: "Detail" },
    ],
    rows,
    openKey,
    title: `${step.n} · ${step.title}`,
    forward,
    renderPanel: (r) =>
      (r.key === state.deSeriesKey && state.intermittency)
        ? prepareStepBody(step, combinedCallout)
        : `<span class="spinner-line">loading ${esc(r.key)}…</span>`,
    footNote: "Decisions are recorded per series — an answer here is not a statement about the others.",
  });
}

function renderPrepareStep(screen) {
  if (!state.provenanceSeries || !state.intermittency) {
    return `<div class="card"><span class="spinner-line">preparing series 1 of ${state.seriesOptions ? state.seriesOptions.length : "…"}…</span></div>`;
  }
  const i = PREPARE_STEPS.findIndex((s) => s.screen === screen);
  const step = PREPARE_STEPS[i];
  const prev = i > 0 ? PREPARE_STEPS[i - 1].screen : 11;
  const next = i < PREPARE_STEPS.length - 1 ? PREPARE_STEPS[i + 1].screen : null;
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  const idx = (state.seriesOptions || []).findIndex((s) => s.key === state.deSeriesKey);
  const total = (state.seriesOptions || []).length;
  const needCount = computeNeedCount();

  const inter = state.intermittency.diagnosis;
  const seas = state.seasonalityResult;
  const combinedCallout =
    step.n === 18 && inter && seas && seas.applicable
      && (inter.label === "Intermittent" || inter.label === "Lumpy") && seas.strength === "strong"
      ? `<div class="callout-blue"><b>${esc(inter.label)}</b> and strongly seasonal — two independent findings.
           Croston-family methods carry no seasonal structure, so this combination goes to step 20 as a
           flagged case rather than a default route.</div>`
      : "";

  const forward = next
    ? `<button class="pill dark" data-action="goto-step" data-screen="${next}">Next: ${esc(PREPARE_STEPS[i + 1].title.toLowerCase())} →</button>`
    : `<button class="pill dark" data-action="finish-phase-e" ${state.busy ? "disabled" : ""}>${state.busy ? "Finishing…" : "To routing →"}</button>`;

  const LEDES = {
    14: "How often demand happens and how much it varies when it does. It decides which model families fit this series.",
    15: "Gaps left in the target after provenance. Interpolation is fitted on train only and applied forward.",
    16: "Points far from the seasonal pattern. Decide what the models should see — the original values are kept either way.",
    17: "Whether the spread grows with the level. A transform can steady it; it is fitted on train and undone on the forecast.",
    18: "How strong the repeating pattern is at the seasonal period, measured on train.",
  };
  const pos = PREPARE_STEPS.findIndex((x) => x.screen === screen);
  const side = panel("Decisions in Prepare", `<ul class="checks">
      ${checkItem("done", "Split", "locked", "✓")}
      ${checkItem("done", "Gap provenance", "applied", "✓")}
      ${PREPARE_STEPS.map((x, j) => checkItem(j < pos ? "done" : j === pos ? "current" : "todo", esc(x.title), "", j < pos ? "✓" : String(x.n))).join("")}
      ${checkItem("todo", "Layers", "optional add-ons · step 18.5", "L")}
    </ul>`) + `<div class="note-box">Prepare reports and records. It never routes — step 20's eligibility gate owns the label → model map.</div>`;
  const body = isPanel()
    ? renderPrepareTable(step, combinedCallout, forward)
    : panel("", prepareStepBody(step, combinedCallout));
  return `
    ${pageHead({ title: step.title, lede: LEDES[step.n] || "",
      actions: isPanel() ? "" : renderSeriesPicker(),
      meta: `<div class="page-meta">${isPanel()
        ? `${total} series · ${needCount} decision${needCount === 1 ? "" : "s"} outstanding across Prepare`
        : `${esc(current.label)} · series ${idx >= 0 ? idx + 1 : 1} of ${total || 1} · ${needCount} decision${needCount === 1 ? "" : "s"} outstanding`}</div>` })}
    ${withSide(body, side)}
    ${pageFoot(`<button class="pill ghost" data-action="goto-screen" data-screen="${prev}">← Back</button>`, forward,
      `${needCount} decision${needCount === 1 ? "" : "s"} outstanding`)}
  `;
}

// ---------------------------------------------------------------- Phase E2 (steps 19-21)
function eligStatusLabel(status) {
  return { eligible: "eligible", degraded: "degraded", disabled: "disabled", disqualified: "disqualified" }[status] || status;
}

function renderEligibilityRow(r) {
  const selectable = r.status === "eligible" || r.status === "degraded";
  return `
    <tr class="elig-${r.status}">
      <td>${selectable ? `<input type="checkbox" class="elig-checkbox" data-action="elig-toggle-row" data-id="${esc(r.id)}" ${r.selected ? "checked" : ""} ${state.busy ? "disabled" : ""}>` : ""}</td>
      <td><b>${esc(r.model)}</b> · ${esc(r.variant)}</td>
      <td><span class="status-badge ${r.status}">${eligStatusLabel(r.status)}</span></td>
      <td style="max-width:360px">
        <div>${esc(r.description || r.reason)}</div>
        ${r.description ? `<div class="mono-note" style="margin-top:3px">${esc(r.reason)}</div>` : ""}
      </td>
    </tr>`;
}

function renderEligibilityConfigForm() {
  const el = state.eligibility;
  const t = el.thresholds;
  return `
    <div class="elig-config-form">
      ${Object.keys(t).map((k) => `
        <label>${k}
          <input type="number" step="0.01" data-action="elig-threshold" data-key="${k}" value="${t[k]}">
        </label>`).join("")}
    </div>`;
}

/**
 * Steps 19-21 as a table. The row says what the gate allowed and how
 * much of it is ticked; opening a series gives its full gate table, the
 * profile inputs and the threshold editor — the whole screen, unchanged.
 */
function renderEligibilityTable(body, forward = "") {
  const summary = state.eligibilitySummary;
  if (!summary) return `<div class="op-subpanel"><span class="spinner-line">running the gate for every series…</span></div>`;
  const openKey = openSeriesFor(state.screen);
  const pooled = state.pooledConfig;
  const rows = summary.map((r) => {
    if (r.error) {
      return { key: r.series_key, openable: false, tickable: false, note: "unavailable",
                cells: [`<b>${esc(r.label)}</b>`, `<span class="pill small on-red">unavailable</span>`,
                        `<span class="mono-note">${esc(r.error)}</span>`, "—"] };
    }
    const prof = r.profile || {};
    return {
      key: r.series_key,
      // Ticked when anything at all is selected for this series. The
      // control exists because dropping a series used to mean opening it
      // and unticking every model one by one -- a six-click way to say
      // "not this one".
      checked: r.selected > 0,
      cells: [
        `<b>${esc(r.label)}</b>`,
        `<span class="mono-note">${esc(prof.label || "—")} · n ${fmtNum(prof.n)}</span>`,
        r.no_model_eligible
          ? `<span class="pill small on-red">nothing survived</span>`
          : r.selected
            ? `<span class="pill small">${r.selected} of ${r.eligible} selected</span>`
            : `<span class="pill small amber">not running</span>`,
        `<span class="mono-note">${esc(r.branch_summary || "")}</span>`,
      ],
    };
  });

  // The pooled model is ONE model across the panel, so it gets one row
  // rather than three inside every series. It used to live in each
  // series' gate, which put a file-wide decision in a per-series place:
  // ticking lightgbm for P0 and catboost for P1 reads as a choice and is
  // really a contradiction, since both name the same pooled fit.
  // One row per booster rather than one row for all three. They are
  // three models that compete, so they get three rows like every other
  // candidate -- and each carries its own tick, so turning one on is the
  // same gesture as turning any model on. The series checklist lives
  // inside each one because the pool is a property of the pooled MODEL,
  // and reading it on the row you are enabling beats remembering that it
  // was set somewhere else.
  if (pooled && pooled.available) {
    const on = new Set(pooled.estimators || []);
    const inPool = (pooled.series || []).filter((x) => x.in_pool).length;
    const nSeries = (pooled.series || []).length;
    (pooled.estimator_options || []).forEach((e) => {
      rows.push({
        key: `${POOLED_ROW}${e}`,
        checked: on.has(e),
        cells: [
          `<b style="color:var(--ink-2)">Pooled · ${esc(e)}</b>`,
          `<span class="mono-note">one model, trained on every series at once</span>`,
          on.has(e)
            ? `<span class="pill small">competing</span>`
            : `<span class="mono-note">off</span>`,
          `<span class="mono-note">${on.has(e)
            ? `${inPool} of ${nSeries} series feed the pool`
            : "a full extra pass over the panel, so it is opt-in"}</span>`,
        ],
      });
    });
  }

  return renderSeriesTable({
    headers: [
      { label: "Series", width: "190px" },
      { label: "Profile", width: "210px" },
      { label: "Selected", width: "180px" },
      // A sentence, not a value. Left nowrap it forced the table to 1250px
      // inside a 1168px pane at a 1520px viewport -- the gate screen
      // scrolled sideways on any window narrower than the one it was
      // designed at.
      { label: "Branches", wrap: true },
    ],
    rows,
    openKey,
    action: "eligibility-open",
    title: "19–21 · Model gate",
    forward,
    checkbox: {
      head: "RUN",
      action: "elig-toggle-series",
      label: (r) => (r.key.startsWith(POOLED_ROW)
        ? `compete with the pooled ${r.key.slice(POOLED_ROW.length)} model`
        : `include ${seriesLabelFor(r.key)} in the run`),
    },
    renderPanel: (r) => (r.key.startsWith(POOLED_ROW)
      ? renderPooledPanel(r.key.slice(POOLED_ROW.length))
      : (r.key === state.deSeriesKey && state.eligibility) ? body()
        : `<span class="spinner-line">running the gate for ${esc(r.key)}…</span>`),
    footNote: "Untick a series in the RUN column to drop it entirely — no need to open it. "
      + "Model ticks inside a series apply to that series alone; the pooled row is file-wide.",
  });
}

/** The pooled model's own settings: which boosters compete, and whose
 *  rows teach the panel. Both are file-wide, which is why they are here
 *  and not repeated inside each series. */
function renderPooledPanel(estimator) {
  const p = state.pooledConfig;
  if (!p) return `<span class="spinner-line">loading the pooled settings…</span>`;
  const chosen = new Set(p.estimators || []);
  const inPool = (p.series || []).filter((x) => x.in_pool).length;
  const on = chosen.has(estimator);
  return `
    <div class="callout-blue">One estimator trained on every series at once, so a short series borrows
      the shape the others share. It competes as a row inside each series' results, scored on that
      series' own folds against that series' own benchmark — so the MASE beside it is a like-for-like
      comparison with the per-series models, not a different measurement.</div>

    <div class="step-card" style="margin-top:12px">
      <div class="step-num">${esc(String(estimator).toUpperCase())} · ${on ? "COMPETING" : "OFF"}</div>
      <div class="mono-note">A booster is a full extra pass over the whole panel — the most expensive
        row on the table — so it is opted into rather than inherited. Every booster sees the same
        features and the same folds, so their scores compare directly with each other and with the
        per-series models.</div>
      <div class="pill-row" style="margin-top:8px">
        <span class="pill small ${on ? "dark" : ""}" data-action="pooled-estimator"
              data-value="${esc(estimator)}">${on ? "competing — click to turn off" : "turn on"}</span>
      </div>
    </div>

    <div class="step-card" style="margin-top:12px">
      <div class="step-num">WHOSE ROWS TEACH THE PANEL · ${inPool} OF ${(p.series || []).length}</div>
      <div class="mono-note">Shared by every pooled booster: they are the same pool, trained the same
        way, differing only in the estimator.</div>
      <div class="mono-note">Untick a series that is real but unrepresentative — a clearance line, a
        pilot store — to stop it teaching the others its shape. It is still forecast, and it still
        learns from its own history; this only controls what it contributes to everyone else.</div>
      <div class="elig-table-wrap" style="margin-top:8px">
        <table class="elig-table">
          <thead><tr><th style="width:56px">IN POOL</th><th>SERIES</th><th>ROWS</th></tr></thead>
          <tbody>
            ${(p.series || []).map((sr) => `
              <tr>
                <td><input type="checkbox" class="elig-checkbox" data-action="pooled-series"
                     data-key="${esc(sr.key)}" ${sr.in_pool ? "checked" : ""}
                     aria-label="${esc(sr.label)} feeds the pool"></td>
                <td><b>${esc(sr.label)}</b></td>
                <td class="mono-note">${sr.rows.toLocaleString()}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>
    </div>`;
}

function renderScreen13() {
  if (!state.eligibility) {
    return `<div class="card">${phaseBreadcrumb("E2")}<span class="spinner-line">building the decision profile…</span></div>`;
  }
  const el = state.eligibility;
  const p = el.profile;
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };

  const terminal = el.no_model_eligible
    ? `<div class="banner error"><span class="banner-title">no_model_eligible</span><br>${esc(el.no_model_eligible_note)}</div>`
    : "";

  const runWarnings = (el.warnings || []).length
    ? `<div class="banner warn">${el.warnings.map((w) => `<div>${esc(w)}</div>`).join("")}</div>`
    : "";

  const demoted = p.seasonal_strength < 0.3 && p.m > 24
    ? `<div class="step-card amber"><div class="step-headline">Demoted to penalties</div><div class="mono-note">seasonal_strength ${p.seasonal_strength} &lt; 0.3 and m ${p.m} &gt; 24 -- ranks SARIMA down, never removes it. Validation decides.</div></div>`
    : "";

  const body = () => `
      ${terminal}
      ${runWarnings}

      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table">
          <thead><tr><th></th><th>MODEL · VARIANT</th><th>STATUS</th><th>WHY</th></tr></thead>
          <tbody>${el.rows.map(renderEligibilityRow).join("")}</tbody>
        </table>
      </div>
      <div class="pill-row" style="margin-top:8px">
        <span class="pill small" data-action="elig-select-all">select all eligible</span>
        <span class="pill small" data-action="elig-select-none">select none</span>
        <span class="subtle">${el.eligible_count} eligible · ${el.degraded_count} degraded · ${el.disqualified_count} disqualified · ${el.disabled_count} disabled</span>
      </div>

      <div class="step-grid" style="margin-top:12px">
        <div class="step-card">
          <div class="step-num">19 · PROFILE INPUTS</div>
          <div class="mono-note">trend ${p.trend_strength} · seasonal ${p.seasonal_strength} · break ${p.structural_break}</div>
          <div class="mono-note">observed_frac ${p.observed_frac} · gap_pct ${p.gap_pct}</div>
          <div class="mono-note">zero_pct ${p.zero_pct} · events ${p.n_nonzero_events} · negative ${p.negative}</div>
          <div class="mono-note">known_ahead_exog ${p.n_known_ahead_exog} (${Object.keys(p.known_ahead_exog).filter((k) => p.known_ahead_exog[k]).join(", ") || "none"})</div>
          <div class="mono-note">est_features ${p.estimated_feature_count} · L1 hybrid ${p.hybrid_enabled ? "on" : "off"} <span class="subtle">(step 18.5)</span></div>
        </div>
        ${demoted}
        <div class="step-card">
          <div class="step-num">20 · THRESHOLDS</div>
          ${state.eligibilityConfigOpen ? renderEligibilityConfigForm() : `<div class="mono-note">arima ${el.thresholds.arima_min_rows} · prophet ${el.thresholds.prophet_min_rows} · rf ${el.thresholds.rf_min_rows}</div><div class="mono-note">xgb ${el.thresholds.xgb_min_rows} · events ${el.thresholds.min_nonzero_events} · trend ${el.thresholds.trend_strength_threshold}</div>`}
          <span class="pill small" data-action="elig-toggle-config" style="align-self:flex-start">${state.eligibilityConfigOpen ? "done" : "edit config"}</span>
        </div>
      </div>
  `;

  const shape = runShape();
  const forwardLabel = state.busy ? "…"
    : shape === "pooled" ? "Run the pooled model →"
    : shape === "none" ? "Nothing selected →"
    : "Run selected →";
  const forward = `<button class="pill dark" data-action="continue-eligibility" ${state.busy || shape === "none" ? "disabled" : ""}>${forwardLabel}</button>`;

  return `
    ${pageHead({ title: isPanel() ? "Which models are allowed to compete" : `Eligibility · ${current.label}`,
      lede: "The gate decides what is allowed to compete, not who wins. It stays permissive and lets rolling-origin validation discriminate.",
      meta: `<div class="page-meta">${isPanel()
            ? `${(state.seriesOptions || []).length} series · one gate each · open a series to pick its models`
            : `n ${fmtNum(p.n)} · m ${p.m} · h ${p.h} · ${esc(p.intermittency_label || "n/a")}`}</div>`,
      actions: isPanel() ? "" : renderSeriesPicker() })}
    ${isPanel() ? renderEligibilityTable(body, forward) : panel("", body())}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-12">← Back</button>`, forward, esc(el.branch_summary))}
  `;
}

function renderScreen14() {
  const el = state.eligibility;
  const ft = state.featuresResult;
  const fit = state.fitResult;
  const ranPhaseF = ft && !ft.skipped;
  const backAction = fit ? "back-to-16" : ft ? "back-to-15" : "back-to-13";
  const stage = fit ? "G" : ranPhaseF ? "F" : "E2";
  let fitLine = "";
  if (fit && fit.is_fallback) {
    fitLine = `
fit result         no_model_eligible — drift/mean fallback emitted`;
  } else if (fit && fit.rows) {
    const best = fit.rows.find((r) => !r.is_benchmark && !r.failed);
    fitLine = `
folds validated    ${fit.n_folds} rolling-origin
best by MASE       ${best ? `${esc(best.model)} · ${esc(best.variant)} (${best.mase})` : "none beat the benchmark"}`;
  }
  return `
    ${pageHead({ title: "Run summary", lede: `Split, Prepare, eligibility${ranPhaseF ? ", features" : ""}${fit ? " and validation" : ""} are complete.` })}
    <div class="panel">
      <div class="subtle">${esc(state.filename)} has a locked chronological split, resolved target provenance, diagnosed intermittency/missingness/outliers/variance/seasonality, a model-eligibility decision, and base-validated forecasts for every shortlisted model — all fitted on train only.</div>
      <div class="kv">horizon           ${state.splitResult.horizon} periods
seasonal period   ${state.splitResult.seasonal_period}
train / test      ${state.splitResult.windows.map((w) => `${w.rows}`).join(" / ")} rows
folds             ${(state.splitResult.fold_plan || []).length} × ${state.splitResult.fold_size} rows, rolling origin
series below gate ${state.splitResult.below_gate_count} of ${state.splitResult.n_series} (not modelled)${el ? `
eligible models   ${el.eligible_count} eligible · ${el.degraded_count} degraded · ${el.disqualified_count} disqualified
carried forward   ${el.selected.length} selected — ${el.branch_summary}` : ""}${ranPhaseF ? `
features (${esc(ft.family)}) ${ft.generated_count} generated → ${ft.kept_count} kept
usable train rows ${ft.usable_training_rows} (${ft.dropped_head_rows} head rows dropped)` : ft && ft.skipped ? `
Phase F            skipped — classical-only eligible set` : ""}${fitLine}</div>
    </div>
    ${pageFoot(`<button class="pill ghost" data-action="${backAction}">← Back</button>`,
      `<button class="pill ghost" data-action="start-over">Start over</button>`)}
  `;
}

// ---------------------------------------------------------------- Phase F (steps 22-27)
const FEATURE_GROUP_LABELS = {
  calendar: "Calendar", holidays: "Holidays", target_lags: "Target lags",
  rolling: "Rolling, expanding, differences", exogenous: "Exogenous", detrending: "Detrending",
};
const FEATURE_GROUP_ORDER = ["calendar", "holidays", "target_lags", "rolling", "exogenous", "detrending"];
const FEATURES_STATUS_CLASS = { kept: "eligible", applied: "eligible", degraded: "degraded", pruned: "disabled", skipped: "disabled", excluded: "disabled", rejected: "disqualified" };

/**
 * What the h == m collision cost, in the run's own numbers.
 *
 * The horizon lags (h, 2h, 3h) and the seasonal lags (m, 2m, 3m) are one
 * set, so when h equals m the six intended lags are three: the model
 * keeps "where was it a cycle ago" and loses "how has it moved recently"
 * entirely. `target_lag_plan` widens around that with (m/2, 4m).
 *
 * The old wording named both of those every time, which is wrong under
 * the direct strategy: a direct model cannot read a lag shorter than its
 * own horizon, and m/2 < h whenever h == m, so a direct run only ever
 * gains 4m. Name what was actually added.
 */
function lagCollisionNote(ft) {
  if (!ft.lag_collision_widened) return "";
  const plan = ft.lag_plan || {};
  const base = (plan.base || []).join(", ");
  const added = (plan.added || []).join(", ");
  const short = (plan.final || []).length ? Math.min(...plan.final) : null;
  const floorNote = plan.strategy === "direct"
    ? ` A direct model cannot read a lag shorter than its horizon, so the shortest lag available is ${esc(String(short))} — half a cycle (${esc(String(Math.floor(plan.m / 2)))}) is below that floor and cannot be used.`
    : "";
  return `<div class="banner warn">
    h = m = ${esc(String(plan.m))} — the horizon lags and the seasonal lags are the same numbers,
    so the six intended lags collapse to ${esc(String((plan.base || []).length))}: ${esc(base)}.
    Widened deliberately rather than accepted silently — added ${added ? esc(added) : "nothing that clears the floor"}.${floorNote}
  </div>`;
}

function renderFeatureCard(c) {
  const cls = FEATURES_STATUS_CLASS[c.status] || "disabled";
  return `
    <div class="step-card ${cls === "disqualified" ? "red" : cls === "degraded" ? "amber" : ""}">
      <div class="step-num">${esc(c.status.toUpperCase())} · ${esc(c.library || "-")}</div>
      <div class="step-headline" style="font-size:14px">${esc(c.name)}</div>
      <div class="mono-note">${esc(c.how)}</div>
      ${c.reason ? `<div class="mono-note">${esc(c.reason)}</div>` : ""}
    </div>`;
}

function renderFeaturesConfigForm() {
  const ft = state.featuresResult;
  const cfg = ft.config;
  return `
    <div class="elig-config-form">
      <label>feature_budget
        <input type="number" min="1" data-action="features-budget" value="${cfg.feature_budget}">
      </label>
    </div>`;
}

/**
 * The known-ahead switch, per exogenous column.
 *
 * Whether a regressor's FUTURE value exists at forecast time is a fact
 * about the user's planning process, not about the data: `price` is
 * unknowable for a retailer reacting to a competitor and perfectly known
 * for one whose price list is set a quarter ahead. The backend's default
 * is a name heuristic that excludes anything it cannot vouch for, which
 * is the right default and the wrong final answer -- so each column gets
 * a switch, and the row says which of the two is currently in force.
 *
 * Turning one on is not free, and the row says so: a known-ahead column
 * is read at time t, so the exported bundle then demands a future value
 * for it on every forecast call.
 */
function renderKnownAheadToggles(ft, readOnly = false) {
  const cols = ft.exog_columns || [];
  if (!cols.length) return "";
  return `
    <div class="step-card" style="margin-bottom:10px">
      <div class="step-num">KNOWN AHEAD AT FORECAST TIME?</div>
      <div class="mono-note">${readOnly
        ? `What the POOLED model is built with. These answers belong to the pooled model, not to any
           series in it: switching a column here changes the pooled model, and switching one on a
           series' own features screen does not reach it.`
        : `A regressor can only be read at time t if you will know its future value when you forecast.
        The default below is a guess from the column name — switch one on where your own planning says you will have the number,
        and the saved bundle will require you to supply it for every future period.`}</div>
      ${cols.map((c) => `
        <div class="toggle-row" style="margin-top:10px;align-items:flex-start">
          <span class="toggle-switch ${c.known_ahead ? "on" : ""}" data-action="${
                 readOnly ? "pooled-features-known-ahead" : "features-known-ahead"}"
                data-column="${esc(c.column)}" data-next="${c.known_ahead ? "false" : "true"}"
                style="flex:0 0 auto;margin-top:2px"
                title="${c.known_ahead ? "switch off — exclude this column" : "switch on — include this column at t"}"></span>
          <div style="flex:1 1 auto;min-width:0">
            <div><b>${esc(c.column)}</b> <span class="subtle">${c.known_ahead
              ? "included at t — you supply future values"
              : "excluded — would need its own forecast to use safely"}</span></div>
            <div class="mono-note">${c.overridden
              ? `your choice · the name heuristic said ${c.heuristic ? "known-ahead" : "not known-ahead"}`
              : "from the name heuristic"}</div>
          </div>
          ${c.overridden
            ? `<span class="pill small" data-action="${
                 readOnly ? "pooled-features-known-ahead" : "features-known-ahead"}"
                 data-column="${esc(c.column)}" data-next="auto" style="flex:0 0 auto">reset</span>`
            : ""}
        </div>`).join("")}
    </div>`;
}

/**
 * One feature set, as a whole report: the family pills, the four stat
 * cards, the strategy and holiday controls, and every candidate grouped
 * and marked kept or pruned.
 *
 * Lifted out of `renderScreen15` so the pooled model's feature set can
 * be shown the same way. It is the same build -- one feature set, with
 * generation, pruning and selection all run on real rows -- so showing
 * it through a different renderer would have meant two descriptions of
 * one thing, drifting apart.
 *
 * `opts.readOnly` drops the controls: the family, strategy and holiday
 * pills act on the OPEN SERIES, and the panel's feature set has no
 * series to act on.
 */
function featuresBody(ft, opts = {}) {
  // `readOnly` is really "this is the POOLED set": the controls stay, but
  // every one of them writes to the pooled config instead of the open
  // series'. Rendering them against the series config is what let a
  // pooled dialog silently re-specify the pool from a series' screen.
  const readOnly = !!opts.readOnly;
  const act = (name) => (readOnly ? `pooled-${name}` : name);
  const groups = FEATURE_GROUP_ORDER
    .map((g) => ({ key: g, items: (ft.candidates || []).filter((c) => c.group === g) }))
    .filter((g) => g.items.length);
  const linearCallout = ft.linear_reclassification
    ? `<div class="callout-blue">25.5 · Ratio re-check — the step 19 estimate is replaced, not trusted.<br>
        realised: ${ft.kept_count} features · usable rows: ${ft.usable_training_rows} · ratio ${ft.linear_reclassification.ratio}× → <b>${esc(ft.linear_reclassification.status)}</b><br>
        <span class="mono-note">${esc(ft.linear_reclassification.note)}</span></div>`
    : `<div class="callout-blue">25.5 · Ratio re-check — not applicable to ${esc(ft.family)}.<br>
        realised: ${ft.kept_count} features · usable rows: ${ft.usable_training_rows} · ratio ${ft.ratio}× (shown above, not a pass/fail here).<br>
        <span class="mono-note">RandomForest/XGBoost's eligibility gate checks row count, intermittency label, and trend/detrending — not obs-to-feature ratio, so there's no step 20C band to re-check for this family.</span></div>`;
  return `
      ${readOnly
        ? `<div class="pill-row" style="margin-bottom:8px"><span class="mono-note">FAMILY</span>
             <span class="pill small dark">${esc(ft.family)}</span></div>`
        : (ft.available_families.length > 1 ? `<div class="pill-row" style="margin-bottom:8px">
        <span class="mono-note">FAMILY</span>
        ${ft.available_families.map((f) => `<span class="pill small ${f === ft.family ? "dark" : ""}" data-action="features-family" data-family="${f}">${f}</span>`).join("")}
      </div>` : "")}
      <div class="callout-blue">${readOnly
        ? "One feature set for the whole panel, selected on the longest contributing series and forced on every series in the pool. Fitted on training rows only, then discarded. "
          + "<b>These settings are the pooled model's own</b> — strategy, evaluation, holiday calendar, "
          + "feature budget and known-ahead answers. Editing them here changes this model and nothing "
          + "else; editing a series' own features screen changes that series and never reaches this model."
        : "Fitted on this fold's training portion only, then discarded. Nothing here is a global feature matrix."}</div>

      <div class="elig-stat-row" style="margin-top:10px">
        <div class="step-card"><div class="step-num">GENERATED</div><div class="step-headline">${ft.generated_count}</div></div>
        <div class="step-card"><div class="step-num">AFTER PRUNING</div><div class="step-headline">${ft.kept_count}</div></div>
        <div class="step-card"><div class="step-num">USABLE ROWS</div><div class="step-headline">${ft.usable_training_rows}</div><div class="mono-note">-${ft.dropped_head_rows} head rows</div></div>
        <div class="step-card"><div class="step-num">RATIO</div><div class="step-headline">${ft.ratio}×</div></div>
      </div>

      <div class="pill-row" style="margin:10px 0">
        <span class="mono-note">EVALUATION</span>
        ${(ft.evaluation_modes || ["full", "budgeted"]).map((mo) => `
          <span class="pill small ${mo === ft.evaluation_mode ? "dark" : ""}" data-action="${act("features-evaluation")}" data-mode="${esc(mo)}" ${state.busy ? "disabled" : ""}>${mo === "full" ? "every day" : "time-budgeted"}</span>`).join("")}
        <span class="subtle">${
          ft.evaluation_mode === "full"
            ? "every day in each fold and in test is checked, so every model is scored on identical evidence — slower, and the ranking is a comparison rather than an estimate"
            : "slow models are checked on fewer days to bound the run time; those rows carry a caveat saying how many"
        }</span>
      </div>

      <div class="pill-row" style="margin:10px 0">
        <span class="mono-note">STRATEGY</span>
        ${ft.forecast_strategies.map((s) => `<span class="pill small ${s === ft.forecast_strategy ? "dark" : ""}" data-action="${act("features-strategy")}" data-strategy="${s}">${s}</span>`).join("")}
        <span class="subtle">h = ${ft.horizon} · m = ${ft.seasonal_period}${ft.forecast_strategy === "direct" ? " · lag ≥ h only" : " · lag ≥ 1, errors compound"}</span>
      </div>

      <div class="pill-row" style="margin:10px 0">
        <span class="mono-note">HOLIDAYS</span>
        <label class="field-inline">
          <select data-action="${act("features-country")}">
            <option value="" ${!ft.config.country ? "selected" : ""}>(none) — off</option>
            ${Object.keys(state.holidayCountries || {}).map((c) =>
              `<option value="${c}" ${c === ft.config.country ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </label>
        ${(state.holidayCountries || {})[ft.config.country] && (state.holidayCountries || {})[ft.config.country].length ? `
        <label class="field-inline">
          <select data-action="${act("features-subdiv")}">
            <option value="">(whole country)</option>
            ${(state.holidayCountries || {})[ft.config.country].map((sd) =>
              `<option value="${esc(sd)}" ${sd === ft.config.subdiv ? "selected" : ""}>${esc(sd)}</option>`).join("")}
          </select>
        </label>` : ""}
        <span class="subtle">${holidayNote(ft)}</span>
      </div>
      ${lagCollisionNote(ft)}
      ${ft.pruning.vif_threshold != null ? `<div class="callout-blue" style="margin-bottom:10px">26.2 · Multicollinearity (VIF) — pairwise correlation (|r| &gt; ${ft.pruning.threshold}) dropped ${ft.pruning.redundant_dropped}; a VIF pass (threshold ${ft.pruning.vif_threshold}) caught ${ft.pruning.vif_dropped} more that no single pair flagged — features jointly redundant with a <i>combination</i> of others. Linear family only.</div>` : ""}

      ${groups.map((g) => `
        <h3 class="dv" style="margin:14px 0 6px">${esc(FEATURE_GROUP_LABELS[g.key])} · ${g.items.filter((c) => c.status === "kept" || c.status === "applied").length}</h3>
        ${g.key === "exogenous" ? renderKnownAheadToggles(ft, readOnly) : ""}
        <div class="step-grid">${g.items.map(renderFeatureCard).join("")}</div>
      `).join("")}

      ${linearCallout}

      <div class="step-card" style="margin-top:12px">
        <div class="step-num">CONFIG</div>
        ${readOnly ? `<label class="field-inline" style="gap:8px">
            <span class="mono-note">feature_budget</span>
            <input type="number" min="1" max="500" step="1" style="width:90px"
                   value="${ft.config.feature_budget}" data-action="pooled-features-budget">
            <span class="subtle">how many candidates the panel's selector may keep</span>
          </label>`
          : state.featuresConfigOpen ? renderFeaturesConfigForm() : `<div class="mono-note">country ${esc(ft.config.country)}${ft.config.subdiv ? "/" + esc(ft.config.subdiv) : ""} · feature_budget ${ft.config.feature_budget}</div>`}
        ${readOnly ? "" : `<span class="pill small" data-action="features-toggle-config" style="align-self:flex-start">${state.featuresConfigOpen ? "done" : "edit config"}</span>`}
      </div>

      <div class="card" style="margin-top:12px">
        <div class="step-num" style="padding:10px 10px 0">LIBRARIES IN PLAY</div>
        <div class="pill-row" style="padding:6px 10px 10px">
          ${ft.libraries_used.map((l) => `<span class="pill small">${esc(l)}</span>`).join("")}
        </div>
      </div>
  `;
}

function renderScreen15() {
  if (!state.featuresResult) {
    return `<div class="card">${phaseBreadcrumb("F")}<span class="spinner-line">generating candidate features…</span></div>`;
  }
  const ft = state.featuresResult;
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };

  if (ft.skipped) {
    return `
      ${pageHead({ title: isPanel() ? "Candidate features" : `Features · ${current.label}`,
        lede: "Features are built only for machine-learning models; this series' eligible set is classical-only." })}
      ${isPanel()
        ? renderFeaturesTable(() => `
            <div class="banner">Phase F is ML-branch only, and this series' eligible set is classical-only — skipped entirely, nothing generated.</div>
            ${renderKnownAheadToggles(ft)}`)
        : panel("", `<div class="banner">Phase F is ML-branch only, and this series' eligible set is classical-only — skipped entirely, nothing generated.</div>
           ${renderKnownAheadToggles(ft)}`)}
      ${pageFoot(`<button class="pill ghost" data-action="back-to-13">← Back</button>`,
        `<button class="pill dark" data-action="features-continue">Continue →</button>`)}`;
  }

  const body = () => featuresBody(ft);

  // The footer's wording -- the step really does go on to fit and
  // validate -- so that is what the dialog offers too.
  const forward = `<button class="pill dark" data-action="features-continue" ${state.busy ? "disabled" : ""}>${state.busy ? "…" : "Fit & validate →"}</button>`;

  return `
    ${pageHead({ title: isPanel() ? "Candidate features" : `Features · ${current.label} · ${ft.family}`,
      lede: "Lags, rolling statistics and calendar terms are generated, profiled, cleaned and pruned on each fold's own training rows.",
      meta: `<div class="page-meta">${isPanel()
            ? (() => {
                // Count what is actually being prepared, not what is in the
                // file. The old line said "6 series" over a table where five
                // of them had been unticked and no features built.
                const total = (state.seriesOptions || []).length;
                const built = (state.featuresSummary || []).filter((r) => !r.not_running).length;
                const n = state.featuresSummary ? built : total;
                return `${n}${n < total ? ` of ${total}` : ""} series · the settings below apply to all of `
                  + `them; each series gets its own fitted numbers`;
              })()
            : `${ft.generated_count} generated → ${ft.kept_count} kept · fold = existing train/validation split`}</div>`,
      actions: isPanel() ? "" : renderSeriesPicker() })}
    ${isPanel() ? `
      ${panel(`Series features · ${(state.featuresSummary || []).filter((r) => !r.not_running).length}`,
        `<div class="sub">One feature set per series, fitted on that series' own training rows. <b>open</b> shows what was generated, pruned and kept for it.</div>`)}
      ${renderFeaturesTable(body, forward)}
      ${renderPooledFeaturesTable()}` : panel("", body())}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-13">← Back</button>`, forward)}
  `;
}

/**
 * Steps 22-27 as a table. A series whose eligible set is classical-only
 * comes back as a SKIPPED row rather than vanishing — a table shorter
 * than the panel leaves the reader to work out which series went
 * missing, which is the one job the screen has.
 */
/**
 * The pooled model's features, which are not a per-series thing.
 *
 * `panel_feature_columns` selects ONCE, on the longest contributing
 * series, and every series in the pool is then built with exactly those
 * columns -- otherwise no two pooled fits would be the same model and the
 * fit cache would be pointless. So this is one feature set with a row per
 * booster that uses it, not a feature set per series: the boosters differ
 * in the estimator, never in the columns.
 */
function renderPooledFeaturesTable() {
  const p = state.featuresPooled;
  if (!p) return "";
  const panel = p.panel;
  const boosters = p.estimators || [];
  const head = `<h3 class="dv" style="margin:18px 0 0">Pooled model features · ${boosters.length}</h3>`;
  if (!panel || !boosters.length) {
    return `${head}
      <div class="mono-note" style="margin-top:4px">${esc(p.note
        || "No pooled model is in this run, so no panel feature set is built.")}</div>`;
  }
  const rows = boosters.map((b) => ({
    key: b.variant,
    cells: [
      `<b>Pooled · ${esc(b.label)}</b>`,
      `<span class="mono-note">${esc(panel.family)}</span>`,
      `<span class="mono-note">${panel.generated_count} → ${panel.kept_count}</span>`,
      `<span class="mono-note">${panel.n_series} series · ${panel.training_rows.toLocaleString()} rows</span>`,
      `<span class="mono-note">selected on ${esc(panel.selected_on_label)}</span>`,
    ],
  }));
  return `${head}
    <div class="mono-note" style="margin-top:4px">One feature set for the whole panel, shared by every
      booster and every series in the pool. The columns are chosen on the longest contributing series
      and then forced on the rest — a pooled model whose columns depended on which series it was
      forecasting would not be one model.</div>
    ${renderSeriesTable({
      headers: [
        { label: "Pooled model", width: "200px" },
        { label: "Family", width: "110px" },
        { label: "Generated → kept", width: "170px" },
        { label: "Trained on", width: "210px" },
        { label: "Columns chosen on", wrap: true },
      ],
      rows,
      openKey: state.featuresPooledOpen,
      action: "features-pooled-open",
      title: "22–27 · Pooled features",
      unit: "pooled model",
      labelFor: (r) => `Pooled · ${(boosters.find((b) => b.variant === r.key) || {}).label || r.key}`,
      renderPanel: () => renderPooledFeatureDetail(panel),
    })}`;
}

/** What one pooled feature set holds, and which series feed it. The report
 *  underneath is the same one a series' dialog shows, drawn by the same
 *  function -- it is the same build, so two renderers would have been two
 *  descriptions of one thing. */
function renderPooledFeatureDetail(panel) {
  const facts = `
    <div class="callout-blue">Selected at the last training origin (${esc(panel.cutoff)}) on
      <b>${esc(panel.selected_on_label)}</b>, the longest series with history before the test window
      (${panel.selected_on_rows.toLocaleString()} rows). Every other series in the pool is built with
      these same columns.${panel.columns_match === false
        ? " <b>The report below was built on that series alone and its kept set differs from the"
          + " panel's — treat the panel's column list as authoritative.</b>" : ""}</div>
    <div class="mono-note" style="margin-top:8px">${panel.kept_count} kept of
      ${panel.generated_count} generated, plus ${panel.identity_columns.length} identity columns added
      when the rows are stacked (<code>${panel.identity_columns.map(esc).join("</code>, <code>")}</code>)
      — what tells one series from another inside one matrix.</div>
    <table class="elig-table sub-table" style="margin-top:10px">
      <thead><tr><th style="width:220px">Series in the pool</th>
        <th style="width:170px">Rows before the origin</th><th>Role</th></tr></thead>
      <tbody>
        ${panel.series.map((x) => `
          <tr><td><b>${esc(x.label)}</b></td>
            <td>${x.rows.toLocaleString()}</td>
            <td><span class="mono-note">${x.selected_on
              ? "the columns were selected on this one" : "built with the selected columns"}</span></td>
          </tr>`).join("")}
      </tbody>
    </table>`;
  if (!panel.report) {
    return `${facts}
      <div class="banner warn" style="margin-top:12px">The full feature report could not be rebuilt for
        this panel. The column list above is what the pooled model uses.</div>`;
  }
  return `${facts}<div style="margin-top:14px">${featuresBody(panel.report, { readOnly: true })}</div>`;
}

function renderFeaturesTable(body, forward = "") {
  const summary = state.featuresSummary;
  if (!summary) return `<div class="op-subpanel"><span class="spinner-line">generating features…</span></div>`;
  const openKey = openSeriesFor(state.screen);
  const rows = summary.map((r) => {
    if (r.error) {
      return { key: r.series_key, openable: false, note: "unavailable",
                cells: [`<b>${esc(r.label)}</b>`, `<span class="pill small on-red">unavailable</span>`, "—", "—", "—"] };
    }
    if (r.not_running) {
      // Unticked at 19-21. It is listed rather than hidden -- a table
      // shorter than the file leaves the omission unexplained -- but it
      // must not read as a series that was prepared, because none of this
      // work was done for it.
      return { key: r.series_key, openable: false, note: "not in this run",
                cells: [`<b style="color:var(--ink-muted)">${esc(r.label)}</b>`,
                        `<span class="pill small amber">unticked at 19–21</span>`,
                        "—", "—", `<span class="mono-note">no features are built for it</span>`] };
    }
    if (r.skipped) {
      return { key: r.series_key,
                cells: [`<b>${esc(r.label)}</b>`, `<span class="pill small">classical only</span>`,
                        "—", "—", `<span class="mono-note">${esc(r.reason || "Phase F skipped")}</span>`] };
    }
    const reclass = r.linear_reclassification;
    return {
      key: r.series_key,
      cells: [
        `<b>${esc(r.label)}</b>`,
        // The family on its own ("tree") read as a setting someone chose.
        // It is a consequence: these are the models you left ticked that
        // take features, and this is the branch they take.
        `<span class="mono-note">${esc(r.family)}</span>${
          (r.family_models || {})[r.family] && r.family_models[r.family].length
            ? `<div class="mono-note">${esc(r.family_models[r.family].join(", "))}</div>` : ""}`,
        `<span class="mono-note">${r.generated_count} → ${r.kept_count}</span>`,
        `<span class="pill small ${r.ratio >= 10 ? "" : "amber"}">${r.ratio}×</span>`,
        `<span class="mono-note">${reclass ? esc(reclass.status) + " at the realised count" : `${r.usable_training_rows} usable rows`}</span>`,
      ],
    };
  });
  return renderSeriesTable({
    headers: [
      { label: "Series", width: "190px" },
      { label: "Family", width: "120px" },
      { label: "Generated → kept", width: "170px" },
      { label: "Ratio", width: "110px", title: "Usable training rows per kept feature." },
      { label: "Note" },
    ],
    rows,
    openKey,
    action: "features-open",
    title: "22–27 · Features",
    forward,
    renderPanel: (r) =>
      (r.key === state.deSeriesKey && state.featuresResult) ? body()
        : `<span class="spinner-line">generating features for ${esc(r.key)}…</span>`,
  });
}

// ---------------------------------------------------------------- Phase G (steps 28-30)
const METRIC_ROLES = [
  { name: "MASE", role: "primary — ranking" },
  { name: "MAE · RMSE", role: "secondary" },
  { name: "MAPE · sMAPE · R²", role: "reporting only" },
  { name: "Bias · coverage", role: "required" },
  { name: "Fold wins · by horizon", role: "required" },
];

// MASE here is scaled against the benchmark (1.00 IS the benchmark), not
// Hyndman's train-referenced MASE; the raw figure rides along as a tooltip.
const FIT_TABLE_COLUMNS = 14;

function renderFoldBreakdown(r, folds) {
  const windows = {};
  (folds || []).forEach((f) => { windows[f.index] = f; });
  const rows = (r.fold_metrics || []).map((f) => {
    const w = windows[f.fold_index];
    const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
    return `
      <tr>
        <td>${f.fold_index}</td>
        <td class="mono-note">${w ? `${esc(w.validate_start_date)} → ${esc(w.validate_end_date)}` : "—"}</td>
        <td>${num(f.mase, 2)}</td>
        <td>${num(f.mae, 1)}</td>
        <td>${num(f.rmse, 1)}</td>
        <td>${r.mape == null && f.mape != null ? "suppressed" : num(f.mape, 1)}</td>
        <td>${num(f.smape, 1)}</td>
        <td>${num(f.r2_oos, 2)}</td>
        <td>${num(f.skill, 2)}</td>
        <td>${f.bias_pct != null ? (f.bias_pct > 0 ? "+" : "") + f.bias_pct.toFixed(1) + "%" : "—"}</td>
        <td>${num(f.coverage_95, 2)}</td>
        <td>${r.is_benchmark ? "—" : f.beats_benchmark ? "✓" : "✗"}</td>
      </tr>`;
  }).join("");

  const horizonRow = (r.by_horizon_mase || []).length
    ? `<div class="mono-note" style="margin-top:6px">MASE by horizon step: ${r.by_horizon_mase.map((v, i) => `h${i + 1} ${v != null ? v.toFixed(2) : "—"}`).join(" · ")}</div>`
    : "";

  const caveatList = (r.caveats || []).length
    ? `<div class="mono-note" style="margin-top:6px">caveats: ${r.caveats.map((c) => esc(c)).join(" · ")}</div>`
    : "";

  return `
    <tr class="fold-detail">
      <td colspan="${FIT_TABLE_COLUMNS}">
        <div class="mono-note" style="margin-bottom:4px">per-fold metrics · ${esc(r.model)} · ${esc(r.variant)}</div>
        <table class="elig-table fit-table">
          <thead><tr>
            <th>FOLD</th><th>VALIDATION WINDOW</th><th>MASE</th><th>MAE</th><th>RMSE</th><th>MAPE%</th>
            <th>sMAPE%</th><th>R²oos</th><th>SKILL</th><th>BIAS%</th><th>COV95</th><th>BEAT?</th>
          </tr></thead>
          <tbody>${rows}</tbody>
        </table>
        ${horizonRow}
        ${caveatList}
      </td>
    </tr>`;
}

/**
 * A blank cell reads as a bug. A metric withheld on purpose should say so
 * and say why, the same way MAPE does on an intermittent series.
 */
function lowEvidenceCell(r) {
  if (!r.low_evidence) return "—";
  return `<span class="mono-note" title="Scored on ${r.points_per_fold} points per fold. Coverage is a proportion — on ${r.points_per_fold} points it can only take ${r.points_per_fold + 1} values, so it would be one observation either way rather than a calibration. Skill and R² divide by the spread of those same few numbers.">suppressed</span>`;
}

function renderFitRow(r, folds) {
  if (r.failed) {
    return `
      <tr class="elig-disqualified">
        <td></td><td></td><td><b>${esc(r.model)}</b> · ${esc(r.variant)}</td>
        <td colspan="${FIT_TABLE_COLUMNS - 3}" class="mono-note">fit failed: ${esc(r.error || "unknown error")}</td>
      </tr>`;
  }
  const key = `${r.model}::${r.variant}`;
  const rowClass = r.is_benchmark ? "" : r.caveats.length ? "elig-degraded" : "elig-eligible";
  const checked = state.fitSelected && state.fitSelected.has(key);
  const carried = state.fitCarry && state.fitCarry.has(key);
  const expanded = state.fitExpanded && state.fitExpanded.has(key);
  const hasFolds = (r.fold_metrics || []).length > 0;
  // The benchmark is always scored -- it is the denominator every other
  // row is reported against, so it is not the user's to drop.
  const carryCell = r.is_benchmark
    ? `<span class="mono-note" title="always scored — it is the denominator">—</span>`
    : `<input type="checkbox" class="elig-checkbox" data-action="fit-toggle-carry" data-key="${esc(key)}" ${carried ? "checked" : ""}>`;
  return `
    <tr class="${rowClass}">
      <td>${r.tunable && !r.is_benchmark ? `<input type="checkbox" class="elig-checkbox" data-action="fit-toggle-select" data-key="${esc(key)}" ${checked ? "checked" : ""}>` : `<span class="mono-note">${r.is_benchmark ? "—" : "n/a"}</span>`}</td>
      <td>${carryCell}</td>
      <td><b>${esc(r.model)}</b> · ${esc(r.variant)}${r.fit_label ? `<br><span class="mono-note">${esc(r.fit_label)}</span>` : ""}</td>
      <td class="${r.is_benchmark ? "" : r.mase != null && r.mase < 1 ? "ok" : "bad"}" title="${
        r.raw_mase != null ? `standard (train-referenced) MASE: ${r.raw_mase.toFixed(3)}` : ""
      }">${r.mase != null ? r.mase.toFixed(2) : "—"}</td>
      <td>${r.mae != null ? r.mae.toFixed(1) : "—"}</td>
      <td>${r.rmse != null ? r.rmse.toFixed(1) : "—"}</td>
      <td>${r.mape != null ? r.mape.toFixed(1) : "suppressed"}</td>
      <td>${r.smape != null ? r.smape.toFixed(1) : "—"}</td>
      <td>${r.skill != null ? r.skill.toFixed(2) : lowEvidenceCell(r)}</td>
      <td>${r.bias_pct != null ? (r.bias_pct > 0 ? "+" : "") + r.bias_pct.toFixed(1) + "%" : "—"}</td>
      <td>${r.coverage_95 != null ? r.coverage_95.toFixed(2) : lowEvidenceCell(r)}${calibratedCoverageNote(r.calibrated, "cross-fold")}</td>
      <td>${r.is_benchmark || r.fold_wins == null ? "—" : `${r.fold_wins}/${r.fold_total}`}</td>
      <td class="mono-note">${r.caveats.length ? `⚠ ${r.caveats.length}` : ""}${
        r.mase == null && r.mae == null && r.rmse == null
          ? ` <span title="every metric for this row came back undefined — the validation window it was scored on holds no usable actuals">no score</span>`
          : ""}</td>
      <td>${hasFolds ? `<span class="pill small" data-action="fit-toggle-folds" data-key="${esc(key)}">${expanded ? "close" : "open"}</span>` : `<span class="mono-note">—</span>`}</td>
    </tr>${expanded && hasFolds ? renderFoldBreakdown(r, folds) : ""}${r.model === "Ensemble" && !r.failed ? renderEnsembleMemberRows(r) : ""}`;
}

/**
 * The Ensemble's members, under its row, with their weights. Each member's
 * TUNE box is the same tick as on its own row: ticking the Ensemble ticks
 * the tunable members, and any one can be unticked to keep it at base.
 * The weights are never tuned; they are re-solved after step 31.
 */
function renderEnsembleMemberRows(r) {
  const e = r.ensemble || {};
  const weights = e.weights || {};
  const tunable = new Set(r.tunes_members || []);
  const sel = state.fitSelected || new Set();
  // Every member the blend was given, not only those with weight: a model
  // the optimiser set to 0% was still added, and hiding it read as if the
  // tick had been ignored.
  const members = (e.members && e.members.length ? e.members : Object.keys(weights));
  return members.map((k) => [k, weights[k] || 0]).map(([k, w]) => `
    <tr class="ens-member-row${w > 0 ? "" : " ens-zero"}">
      <td>${tunable.has(k)
        ? `<input type="checkbox" class="elig-checkbox" data-action="fit-toggle-select" data-key="${esc(k)}"
              aria-label="Tune ${esc(k)}" ${sel.has(k) ? "checked" : ""}>`
        : `<span class="mono-note" title="nothing to tune: its settings were searched at step 29">—</span>`}</td>
      <td></td>
      <td><span class="mono-note">└</span> ${esc(k.replace("::", " · "))} <span class="mono-note">member · ${Math.round(w * 100)}%</span></td>
      <td colspan="11" class="mono-note">${w <= 0
        ? `in the blend at 0% — ${esc(e.method === "equal" ? "no forecasts in common with the others" : "the weighting found it does not improve the blend")}; pick Equal weights below to force a share`
        : tunable.has(k)
        ? (sel.has(k) ? "will be tuned; kept tuned only if validation improves by the 3% margin" : "left at base settings")
        : "nothing to tune — keeps its step 29 settings"}</td>
    </tr>`).join("");
}

const FIT_ALL_STATUS_LABEL = {
  ok: "", skipped: "too short", no_model: "no model", error: "failed",
};

/**
 * Every series on one screen.
 *
 * The thing you cannot get by clicking the dropdown twenty times: which
 * model won for which series, and whether it actually beat that series'
 * own benchmark. A series that produced nothing still gets a row, with
 * the reason -- a table quietly shorter than the panel leaves the user to
 * work out which series went missing, which is the one job this screen
 * has.
 */
/** The pooled model's record across the panel.
 *
 *  Worth stating as one line because no single row can answer it: each
 *  row says who won for that series, and the question "was pooling worth
 *  it on this file" is only visible in the tally. */
/**
 * Steps 28-30 as a series table: one row per series, `open` for that
 * series' full fit.
 *
 * It used to be a bespoke table whose rows switched a dropdown and
 * revealed the results underneath, which meant the comparison across
 * series and the detail of one series fought for the same screen. This
 * is the same pattern every other panel screen uses, so `open` behaves
 * here the way it behaves everywhere else.
 *
 * Rows come from the SERIES LIST, not from the batch result, so a series
 * the batch refused or the gate dropped still gets a row saying so --
 * a table short of the file is the one thing a cross-series table exists
 * to prevent. The caller only draws it once a run has finished; before
 * that the rows would all read "not fitted yet" and `open` would lead
 * nowhere.
 */
function renderFitAllTable(body, forward = "") {
  const options = state.seriesOptions || [];
  if (!options.length) return "";
  const all = state.fitAll;
  const byKey = {};
  (all && all.series ? all.series : []).forEach((r) => { byKey[r.series_key || ""] = r; });
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const openKey = openSeriesFor(state.screen);

  // Which series the gate left in the run. A series unticked there is
  // listed but marked, not hidden: a table that silently dropped it
  // would leave the panel shorter than the file with no explanation,
  // which is the one thing a cross-series table exists to prevent.
  const summary = state.eligibilitySummary || [];
  const dropped = new Set(summary.filter((r) => !(r.selected > 0)).map((r) => r.series_key));
  const pooledOn = ((state.pooledConfig || {}).estimators || []).length > 0;

  const rows = options.map((o) => {
    const r = byKey[o.key];
    if (!r) {
      const out = dropped.has(o.key) && !pooledOn;
      return {
        key: o.key,
        openable: !out,
        // Nothing to search: a series with no fit has no models to tick,
        // and a tick that silently did nothing would be worse than none.
        tickable: false,
        note: out ? "not in this run" : "",
        cells: [
          `<b${out ? ' style="color:var(--ink-muted)"' : ""}>${esc(o.label)}</b>`,
          `<span class="mono-note">${o.length.toLocaleString()}</span>`,
          out
            ? `<span class="pill small amber">unticked on the gate</span>`
            : `<span class="mono-note">not fitted yet</span>`,
          "—", "—", "—", "—",
        ],
      };
    }
    const note = r.status === "ok" ? "" : (r.note || FIT_ALL_STATUS_LABEL[r.status] || r.status);
    if (r.status === "pooled_only") {
      // Covered by the pooled model, never fitted on its own. Showing its
      // pooled number here would make this table claim a fit that did not
      // happen; the pooled table is where that result lives.
      return {
        key: o.key, tickable: false, checked: false, openable: false,
        note: "pooled only",
        cells: [
          `<b style="color:var(--ink-muted)">${esc(o.label)}</b>`,
          `<span class="mono-note">${o.length.toLocaleString()}</span>`,
          `<span class="pill small amber">not fitted on its own</span>`,
          "—", "—", "—",
        ],
      };
    }
    return {
      key: o.key,
      tickable: r.status === "ok",
      checked: ((state.tunePlan[o.key] || {}).tune || []).length > 0,
      cells: [
        `<b>${esc(o.label)}</b>`,
        `<span class="mono-note">${r.rows}</span>`,
        r.status === "ok"
          ? esc(`${r.winner} · ${r.variant}`)
          : `<span class="mono-note">${esc(note)}</span>`,
        num(r.mase, 2),
        r.beats_benchmark == null ? "—" : r.beats_benchmark
          ? '<span class="pill small">beats it</span>'
          : '<span class="pill small amber">loses to it</span>',
        `<span class="mono-note">${r.n_folds != null ? `${r.n_folds} fold${r.n_folds === 1 ? "" : "s"}` : "—"}</span>`,
      ],
    };
  });

  // The pooled tally used to sit in this header: "the pooled model
  // competed for 3 series and won none of them". It is a cross-table
  // claim in the one table that is supposed to make none -- and it read
  // off a different population from the head-to-head card below it, so
  // the two disagreed on screen: "competed for 3" against "1 of 4".
  // It belongs to head to head, which is where it now lives, counted once.
  const inRun = options.length - [...dropped].filter((k) => !pooledOn).length;
  const headline = all
    ? `${all.trained} of ${all.total} trained · ${all.beat_benchmark} beat their own benchmark`
    : `${inRun} of ${options.length} series in this run`;

  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Series results · ${options.length}</h3>
          <div class="mono-note">${esc(headline)}</div>

        </div>
        ${all ? `<span class="pill small" data-action="fit-all-start" ${state.busy ? "disabled" : ""}>re-run all</span>` : ""}
      </div>
      ${renderSeriesTable({
        checkbox: {
          head: "TUNE", action: "fit-series-tune",
          label: (r) => `search ${seriesLabelFor(r.key)} at 31-33`,
        },
        headers: [
          { label: "Series", width: "190px" },
          { label: "Rows", width: "90px" },
          { label: "Winner", width: "250px",
            title: "The best model fitted on this series alone. The pooled model has its own table." },
          { label: "MASE", width: "90px",
            title: "Scaled so the benchmark is 1.00: below 1 beats it, above 1 loses to it." },
          { label: "vs benchmark", width: "160px" },
          { label: "Folds" },
        ],
        rows,
        openKey,
        action: "fit-series-open",
        title: "28–30 · Fit & validate",
        forward,
        renderPanel: (r) => ((r.key === (state.deSeriesKey || "") && (state.fitResult || state.fitProgress))
          ? body()
          : `<span class="spinner-line">loading ${esc(seriesLabelFor(r.key))}…</span>`),
        footNote: "Each series against its own benchmark, fitted on its own history. The pooled model is "
          + "not in this table — it has its own, and the comparison between them is the head-to-head "
          + "table below.",
      })}
    </div>`;
}

/** The invitation to run the batch, and the batch's own progress while it
 *  runs. Only drawn for a panel: on a single series there is nothing to
 *  batch and the button would be a second name for the one below it. */
/**
 * What a run would actually fit, as a shape the labels can speak.
 *
 * The buttons on this screen were written when a run could only mean
 * "fit models for each series", so they said "Train all 6 series" even
 * when the only thing selected was the pooled model -- one model, not
 * six. The loop still walks series, because a pooled model still owes
 * each series a forecast, but nothing is trained six times.
 */
function runShape() {
  // Only a PANEL has a pooled model or a cross-series summary. A
  // single-series file has neither, and `eligibilitySummary` is never
  // loaded for one -- so reading its absence as "nothing is selected"
  // disabled the gate's own forward button and stranded the wizard on
  // every non-panel file. The labels this function drives are a panel
  // concern; everywhere else the original wording is the right one.
  if (!isPanel()) return "local";
  const pooledOn = ((state.pooledConfig || {}).estimators || []).length;
  const summary = state.eligibilitySummary || [];
  const local = summary.some((r) => (r.selected || 0) > 0);
  if (pooledOn && !local) return "pooled";
  if (!pooledOn && local) return "local";
  if (pooledOn && local) return "both";
  return "none";
}

/** How many series a run would actually cover: the ones still ticked on
 *  the gate, or all of them when the pooled model is on, since that
 *  forecasts every series regardless of the per-series ticks. */
function seriesInRun() {
  const all = (state.seriesOptions || []).length;
  if (((state.pooledConfig || {}).estimators || []).length) return all;
  const summary = state.eligibilitySummary || [];
  if (!summary.length) return all;
  return summary.filter((r) => (r.selected || 0) > 0).length;
}

function renderFitAllControl() {
  const total = (state.seriesOptions || []).length;
  const n = seriesInRun();
  if (total <= 1) return "";
  if (state.fitAllProgress && !state.fitAll) {
    const p = state.fitAllProgress;
    const pct = p && p.total ? Math.round((100 * p.current) / p.total) : 0;
    return `
      <div class="card" style="margin-bottom:12px">
        <div class="step-num">TRAINING ALL ${n} SERIES</div>
        <div class="spinner-line">${esc(p.message || "starting…")} ${p.total ? `(${p.current}/${p.total} · ${pct}%)` : ""}</div>
        ${stepElapsedNote(state.fitAllTiming)}
        <div class="mono-note">${runShape() === "pooled"
          ? `One pooled model, trained across the panel, producing a forecast for each series in turn —
             so the counter walks series even though nothing is fitted ${n} times.`
          : `Each series runs the same fit as the single-series button — same folds, same gate, same
             metrics. Every series' result is kept, so <code>open</code> on the table afterwards shows
             them without refitting.`}</div>
      </div>`;
  }
  if (state.fitAll) return "";
  // Before the run, ONE card. The series were chosen on the gate at
  // 19-21 and the models with them, so there is nothing to decide here
  // and nothing to compare yet -- a table, a dropdown or a second button
  // would each be a decision point where there is no decision.
  const pooled = ((state.pooledConfig || {}).estimators || []);
  const perSeries = runShape() === "pooled" ? 0 : (state.eligibilitySummary || [])
    .reduce((a, r) => a + (r.selected || 0), 0);
  const bits = [];
  if (runShape() !== "pooled") {
    bits.push(n === total ? `all ${total} series ticked at 19-21`
                          : `${n} of ${total} series ticked at 19-21`);
    if (perSeries) bits.push(`${perSeries} local model${perSeries === 1 ? "" : "s"} across them`);
  } else {
    bits.push(`no series ticked at 19-21`);
  }
  if (pooled.length) {
    bits.push(`${pooled.length} pooled model${pooled.length === 1 ? "" : "s"} across the whole panel`);
  }
  const trainBtn = `<button class="pill dark" data-action="fit-all-start" ${state.busy || (!n && !pooled.length) ? "disabled" : ""}>${
          !n && !pooled.length ? "Nothing selected" : "Train models →"}</button>`;
  return `
    ${kpiStrip([
      { label: "Series in the run", value: runShape() === "pooled" ? "0" : `${n} / ${total}` },
      { label: "Local models", value: fmtNum(perSeries), sub: "across those series" },
      { label: "Pooled models", value: fmtNum(pooled.length), sub: "one across the panel" },
    ])}
    <div class="panel">
      <div class="panel-head"><h2 class="panel-title">Ready to train</h2><div class="panel-extra">${esc(bits.join(" · "))}</div></div>
      <div class="callout-blue">${!n && !pooled.length
        ? `Nothing is ticked — no series on the gate and no pooled booster — so there is nothing to
           train. Go back to 19-21 to put something in the run.`
        : `Everything this run needs was decided already: the series on the gate at 19-21, the models
           with them. Results are kept per series, so the table that appears afterwards can compare
           them without refitting.`}</div>
    </div>
    ${pageFoot(`<button class="pill ghost" data-action="back-to-13">← Back</button>`, trainBtn)}`;
}


/**
 * The pooled table: one row per BOOSTER, below the per-series table.
 *
 * Kept apart from the series table rather than appended to it, because
 * the columns do not mean the same thing. A series row has ROWS and a
 * WINNER; a pooled row is one model with no winner to name and a row
 * count that would be the whole panel. Sharing a header would mean
 * labelling the columns for whichever table was more important.
 */
function renderPooledResultsTable(forward = "") {
  const models = ((state.fitAll || {}).pooled_models) || [];
  if (!models.length) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const rows = models.map((m) => {
    // A booster left unticked at 19-21 is listed greyed, not hidden: a
    // table shorter than the set of things that could have run leaves
    // the omission unexplained.
    if (!m.selected) {
      // A dash, not an unticked box: the booster never ran, so there is
      // nothing here to keep in or take out of the run.
      return {
        key: POOLED_ROW + m.variant, openable: false, tickable: false, note: "not in this run",
        cells: [
          `<span class="mono-note">—</span>`,
          `<b style="color:var(--ink-muted)">Pooled · ${esc(m.label)}</b>`,
          `<span class="pill small amber">unticked at 19–21</span>`,
          "—", "—", "—",
        ],
      };
    }
    if (!m.scored) {
      return {
        key: POOLED_ROW + m.variant, openable: false, checked: true, note: "scored nothing",
        cells: [
          `<span class="mono-note">—</span>`,
          `<b>Pooled · ${esc(m.label)}</b>`,
          `<span class="mono-note">no series scored it</span>`, "—", "—", "—",
        ],
      };
    }
    return {
      key: POOLED_ROW + m.variant,
      // Read the LIVE setting, not the snapshot the run was taken under.
      // This was a hardcoded `true`, so unticking saved the change and the
      // redraw immediately threw it away.
      checked: ((state.pooledConfig || {}).estimators || []).includes(m.variant),
      cells: [
        `<input type="checkbox" class="elig-checkbox" ${(state.pooledTune || []).includes(m.variant) ? "checked" : ""}
           data-action="pooled-search-toggle" data-key="${esc(m.variant)}"
           aria-label="Search ${esc(m.label)} at 31-33">`,
        `<b>Pooled · ${esc(m.label)}</b>`,
        `<span class="mono-note">${m.scored} of ${(state.seriesOptions || []).length}</span>`,
        num(m.median_mase, 2),
        // Measured inside THIS table, against each series' own benchmark.
        // It replaced "series it won", which counted wins against the
        // local models -- a cross-table comparison, and the thing these
        // tables are kept apart to stop making.
        m.beat_benchmark === m.scored
          ? `<span class="pill small">${m.beat_benchmark} of ${m.scored}</span>`
          : `<span class="pill small ${m.beat_benchmark ? "" : "amber"}">${m.beat_benchmark} of ${m.scored}</span>`,
        `<span class="mono-note">${m.n_folds != null ? `${m.n_folds} fold${m.n_folds === 1 ? "" : "s"}` : "—"}</span>`,
      ],
    };
  });

  const live = models.filter((m) => m.selected && m.scored).length;
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Pooled model results · ${live}</h3>
          <div class="mono-note">One estimator trained across the whole panel, walked over the same
            origins as the local models — so the MASE column compares like with like.</div>
        </div>
      </div>
      ${renderSeriesTable({
        checkbox: {
          // It was labelled TUNE and does not tune: it takes the booster
          // out of the pool entirely, which is what RUN means at 19-21.
          // The ticks that choose which series a search is scored on are
          // the TUNE column INSIDE the dialog.
          head: "RUN", action: "elig-toggle-series",
          label: (r) => `keep ${seriesLabelFor(r.key)} in the run`,
        },
        headers: [
          { label: "Tune", width: "60px",
            title: "Search this pooled model's hyperparameters at 31-33. One tick is ONE search "
                 + "across the whole panel, not one per series." },
          { label: "Pooled model", width: "210px" },
          { label: "Series covered", width: "150px" },
          { label: "Median MASE", width: "130px",
            title: "The middle series' score, not the average — one wild series cannot drag it." },
          { label: "Beat their benchmark", width: "190px",
            title: "How many covered series this model beat the benchmark on, each against its own." },
          { label: "Folds" },
        ],
        rows,
        openKey: state.openPooled,
        action: "pooled-open",
        // The row's own label already says "Pooled · XGBoost", and the
        // modal joins title and label -- so a title naming it again read
        // "28-30 · Pooled — Pooled · XGBoost".
        title: "28–30",
        unit: "pooled model",
        forward,
        renderPanel: (r) => renderPooledResultBody(r.key.slice(POOLED_ROW.length)),
        footNote: "A pooled row is one model, not one per series. <b>RUN</b> keeps it in the pool; "
          + "<b>TUNE</b> sends it into one panel search at 31–33. Both belong to the model, not to "
          + "any series — a series' own ticks are in its own table. The headline is the "
          + "<b>median</b> of its per-series MASEs.",
      })}
    </div>`;
}


/**
 * One pooled booster, opened: what it was trained on and what it scored
 * for each series.
 *
 * Three levels deep in ONE dialog rather than a dialog opening a dialog.
 * A series expands in place to its model table, and a model in that table
 * expands again to its folds, so the series list the comparison lives in
 * stays on screen the whole way down.
 */
function renderHeadToHeadTable() {
  const h = (state.fitAll || {}).head_to_head;
  if (!h || !(h.rows || []).length) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const total = (state.seriesOptions || []).length;
  const rows = h.rows.map((r) => `
    <tbody><tr>
      <td><b>${esc(r.label)}</b></td>
      <td>${esc(`${r.local_model} · ${r.local_variant}`)}</td>
      <td class="${r.winner === "local" ? "ok" : ""}">${num(r.local_mase, 2)}</td>
      <td>${esc(`Pooled · ${r.pooled_label}`)}</td>
      <td class="${r.winner === "pooled" ? "ok" : ""}">${num(r.pooled_mase, 2)}</td>
      <td>${r.winner === "pooled"
        ? `<span class="pill small">pooled</span>`
        : `<span class="pill small amber">local</span>`}</td>
      <td><span class="mono-note">${r.margin_pct != null ? `${r.margin_pct}% lower MASE` : "—"}</span></td>
    </tr></tbody>`).join("");

  const n = (h.excluded || []).length;
  const left_out = n
    ? ` ${n} series — ${h.excluded.map((x) => esc(x.label)).join(", ")} — `
      + `${n === 1 ? "was" : "were"} forecast by the pooled model but never fitted on `
      + `${n === 1 ? "its" : "their"} own, so there is nothing to compare `
      + `${n === 1 ? "it" : "them"} against and ${n === 1 ? "it is" : "they are"} not listed.`
    : "";

  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Head to head · ${h.rows.length} of ${total} series</h3>
          <div class="mono-note">The series fitted <em>both</em> ways. Same folds, same origins, same
            benchmark — the only difference is what the estimator was trained on, which is what makes
            this a comparison rather than two numbers side by side.</div>
        </div>
      </div>
      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table">
          <thead><tr>
            <th style="width:200px">Series</th>
            <th style="width:220px">Local winner</th><th style="width:100px">Local</th>
            <th style="width:200px">Pooled model</th><th style="width:100px">Pooled</th>
            <th style="width:130px">Better</th><th>Margin</th>
          </tr></thead>
          ${rows}
        </table>
      </div>
      <div class="mono-note" style="margin-top:6px"><b>Pooled won ${h.pooled_wins} of ${h.rows.length} ·
        local won ${h.local_wins} of ${h.rows.length}.</b>${left_out} This table decides nothing — which
        configuration a series actually uses is the choice at 34.</div>
    </div>`;
}


function renderPooledResultBody(variant) {
  const m = (((state.fitAll || {}).pooled_models) || []).find((x) => x.variant === variant);
  if (!m) return `<div class="banner warn">No results for this pooled model.</div>`;
  const cfg = state.pooledConfig || {};
  const mode = cfg.untick_mode || "score";
  // `/pooled` answers with a row per series ({key, label, rows, in_pool}),
  // not a list of keys -- the internal config holds keys and the two are
  // easy to confuse. Reading it as keys left every box unticked.
  const inPool = new Set((cfg.series || []).filter((x) => x.in_pool).map((x) => x.key));
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");

  const seriesRows = m.series.map((e) => {
    const open = state.pooledOpenSeries === e.series_key;
    return `
      <tbody class="${open ? "series-open" : ""}">
        <tr>
          <td><input type="checkbox" class="elig-checkbox" data-action="pooled-series"
               data-key="${esc(e.series_key)}" ${inPool.has(e.series_key) ? "checked" : ""}
               aria-label="${esc(e.label)} counts for this pooled model"></td>
          <td><b>${esc(e.label)}</b></td>
          <td><span class="mono-note">${e.rows.toLocaleString()}</span></td>
          <td>${num(e.mase, 2)}</td>
          <td>${e.beats_benchmark ? `<span class="pill small">beats it</span>` : `<span class="pill small amber">loses to it</span>`}</td>
          <td><span class="mono-note">${e.fold_wins != null ? `${e.fold_wins}/${e.fold_total}` : "—"}</span></td>
          <td style="text-align:right"><span class="pill small" data-action="pooled-series-expand"
                data-key="${esc(e.series_key)}">${open ? "▴ hide" : "▾ models"}</span></td>
        </tr>
        ${open ? `<tr class="sub-row"><td colspan="7">
          <div class="sub-panel">${renderPooledSeriesModels(variant, e)}</div></td></tr>` : ""}
      </tbody>`;
  }).join("");

  return `
    <div class="callout-blue">One estimator, trained on every series at once and asked for a forecast
      per series. The rows below are that one model's score for each series, against that series' own
      benchmark — which is what makes them comparable to the local table outside.</div>

    <div class="op-card" style="margin-top:12px">
      <div class="step-num">AN UNTICKED SERIES MEANS</div>
      <div class="pill-row" style="margin-top:6px">
        <span class="pill chip ${mode === "score" ? "blue" : ""}" data-action="pooled-untick-mode"
              data-value="score">Keep it in the pool, ignore its error</span>
        <span class="pill chip ${mode === "pool" ? "blue" : ""}" data-action="pooled-untick-mode"
              data-value="pool">Drop it from the pool entirely</span>
      </div>
      <div class="mono-note" style="margin-top:8px"><b>Keep it in the pool</b> — every series still
        trains the model, so the unticked ones keep lending their history to the shared patterns, and
        the ticks instead say which series this pooled model is <em>for</em>: only they carry it into
        the search at 31–33. The model that gets deployed has seen the whole panel.<br>
        <b>Drop it from the pool</b> — the unticked series leave the training matrix. A smaller panel
        and a different model; they still get a forecast from it, having contributed nothing to it.</div>
    </div>

    <div class="elig-table-wrap" style="margin-top:12px">
      <table class="elig-table series-table">
        <thead><tr>
          <th style="width:56px" title="Keep this series in the pool this model trains on">IN POOL</th>
          <th style="width:200px">Series</th><th style="width:95px">Rows</th>
          <th style="width:90px">MASE</th><th style="width:160px">vs benchmark</th>
          <th title="Folds this model won against the benchmark for this series">Fold wins</th>
          <th style="width:110px"></th>
        </tr></thead>
        ${seriesRows}
      </table>
    </div>
    <div class="mono-note" style="margin-top:6px">The pooled model forecasts every series in the file,
      including ones never fitted on their own — that is the point of pooling. Which of these beat that
      series' local models is the head-to-head table outside, not a column in here.</div>`;
}


/** The models fitted for one series, inside an opened pooled row: the
 *  pooled booster first, then everything fitted on that series alone.
 *  Read from a per-key cache so the series on screen is never disturbed. */
function renderPooledSeriesModels(variant, entry) {
  const key = entry.series_key;
  const fit = state.seriesFits[key];
  if (fit === undefined || fit === null) {
    return `<span class="spinner-line">loading ${esc(entry.label)}…</span>`;
  }
  if (fit.error) return `<div class="banner warn">${esc(fit.error)}</div>`;
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  // This booster and the benchmark, nothing else. The local models were
  // here so the two could be compared side by side, but the row above
  // already carries that comparison as "vs local winner" -- and listing
  // ARIMA and ETS inside a dialog about ONE pooled model made it read as
  // that series' results rather than this model's. The benchmark stays
  // because MASE is defined against it, so without it the column has no
  // stated zero.
  const all = (fit.rows || []).filter((r) => !r.failed);
  const mine = all.filter((r) => r.model === GLOBAL_MODEL && r.variant === variant);
  const bench = all.filter((r) => r.is_benchmark);
  const rows = [...mine, ...bench].map((r) => {
    const mk = `${r.model}::${r.variant}`;
    const open = state.pooledOpenModel === `${key}|${mk}`;
    const hasFolds = (r.fold_metrics || []).length > 0;
    return `
      <tbody class="${open ? "series-open" : ""}">
        <tr>
          <td><b>${esc(r.model)}</b> · ${esc(r.variant)}${
            r.fit_label ? `<div class="mono-note">${esc(r.fit_label)}</div>` : ""}</td>
          <td>${num(r.mase, 2)}</td><td>${num(r.mae, 1)}</td><td>${num(r.rmse, 1)}</td>
          <td>${r.mape != null ? num(r.mape, 1) : `<span class="mono-note">suppressed</span>`}</td>
          <td>${num(r.smape, 1)}</td>
          <td>${num(r.skill, 2)}</td>
          <td>${r.bias_pct != null ? `${r.bias_pct > 0 ? "+" : ""}${r.bias_pct.toFixed(1)}%` : "—"}</td>
          <td>${num(r.coverage_95, 2)}</td>
          <td><span class="mono-note">${r.is_benchmark ? "—" : `${r.fold_wins}/${r.fold_total}`}</span></td>
          <td style="text-align:right">${hasFolds
            ? `<span class="pill small" data-action="pooled-model-folds" data-series="${esc(key)}"
                 data-key="${esc(mk)}">${open ? "▴ hide" : "▾ folds"}</span>`
            : `<span class="mono-note">—</span>`}</td>
        </tr>
        ${open && hasFolds ? `<tr class="sub-row"><td colspan="11">
          <div class="sub-panel sub-panel-2">${renderPooledFolds(r, fit.folds)}</div></td></tr>` : ""}
      </tbody>`;
  }).join("");

  return `
    <div class="mono-note" style="margin-bottom:6px">What the pooled model scored for
      <b>${esc(entry.label)}</b>, beside the benchmark its MASE is defined against. That series' own
      local models are in its own row in the table outside; the comparison with them is the
      <em>vs local winner</em> column above. Whether this model is searched at 31–33 is the TUNE
      tick on its row outside — one tick, one search across the whole panel.</div>
    <table class="elig-table sub-table">
      <thead><tr>
        <th style="width:230px">Model · variant</th><th style="width:72px">MASE</th>
        <th style="width:72px">MAE</th><th style="width:72px">RMSE</th>
        <th style="width:84px" title="Dropped where the target touches zero — a percentage error is undefined there.">MAPE%</th>
        <th style="width:80px">sMAPE%</th><th style="width:72px">Skill</th>
        <th style="width:80px" title="Positive is over-forecasting.">BIAS%</th>
        <th style="width:80px" title="Share of actuals inside the 95% interval.">COV95</th>
        <th>Fold wins</th><th style="width:96px"></th>
      </tr></thead>
      ${rows}
    </table>`;
}


/** One model's folds inside the pooled dialog. A pooled row carries one
 *  column a local row cannot: how much of the panel was legally visible
 *  at that origin, which is what shows the pool growing with the walk
 *  rather than being the whole file every time. */
function renderPooledFolds(r, folds) {
  const windows = {};
  (folds || []).forEach((f) => { windows[f.index] = f; });
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const pooled = (r.fold_metrics || []).some((f) => f.pooled_series != null);
  const body = (r.fold_metrics || []).map((f) => {
    const w = windows[f.fold_index];
    return `
      <tr>
        <td><b>${f.fold_index}</b></td>
        <td><span class="mono-note">${w ? esc(w.train_end_date) : "—"}</span></td>
        <td><span class="mono-note">${w ? `${esc(w.validate_start_date)} → ${esc(w.validate_end_date)}` : "—"}</span></td>
        ${pooled ? `<td><span class="mono-note">${f.pooled_series != null
          ? `${f.pooled_series} · ${f.pooled_rows.toLocaleString()} rows` : "—"}</span></td>` : ""}
        <td>${num(f.mase, 2)}</td><td>${num(f.mae, 1)}</td><td>${num(f.rmse, 1)}</td>
        <td>${f.mape != null ? num(f.mape, 1) : `<span class="mono-note">—</span>`}</td>
        <td>${num(f.smape, 1)}</td>
        <td>${num(f.skill, 2)}</td>
        <td>${f.bias_pct != null ? `${f.bias_pct > 0 ? "+" : ""}${f.bias_pct.toFixed(1)}%` : "—"}</td>
        <td>${num(f.coverage_95, 2)}</td>
        <td>${r.is_benchmark ? "—" : f.beats_benchmark
          ? `<span class="pill small">yes</span>` : `<span class="pill small amber">no</span>`}</td>
      </tr>`;
  }).join("");
  return `
    <table class="elig-table sub-table">
      <thead><tr>
        <th style="width:60px">Fold</th><th style="width:110px">Train ends</th>
        <th style="width:195px">Forecast window</th>
        ${pooled ? `<th style="width:130px" title="Series and rows legally visible at this origin">Pool size</th>` : ""}
        <th style="width:70px">MASE</th><th style="width:70px">MAE</th><th style="width:70px">RMSE</th>
        <th style="width:78px" title="Dropped where the target touches zero — a percentage error is undefined there.">MAPE%</th>
        <th style="width:78px">sMAPE%</th>
        <th style="width:70px" title="Error reduction against the benchmark on this fold: 0 is no better, 1 is perfect, below 0 is worse.">Skill</th>
        <th style="width:76px" title="Positive is over-forecasting.">BIAS%</th>
        <th style="width:76px">Cov 95</th><th title="Did this model beat the benchmark on this fold">Beat?</th>
      </tr></thead>
      <tbody>${body}</tbody>
    </table>
    ${pooled ? `<div class="mono-note" style="margin-top:6px">The pool grows fold to fold because every
      series contributes more history as the origin moves forward. Nothing at or after a fold's origin
      is in it.</div>` : ""}`;
}


/** Open or close a pooled booster's dialog. */
function togglePooledOpen(variant) {
  const key = POOLED_ROW + variant;
  if (state.openPooled === key) {
    state.openPooled = null;
    state.pooledOpenSeries = null;
    state.pooledOpenModel = null;
  } else {
    state.openPooled = key;
  }
  render();
}

/** Expand a series inside the pooled dialog, fetching its stored fit the
 *  first time. Cached per key, so reopening it is free and the series on
 *  screen is never swapped out underneath the dialog. */
async function togglePooledSeriesOpen(key) {
  if (state.pooledOpenSeries === key) {
    state.pooledOpenSeries = null;
    state.pooledOpenModel = null;
    render();
    return;
  }
  state.pooledOpenSeries = key;
  state.pooledOpenModel = null;
  render();
  await ensureSeriesFit(key);
  render();
}

/** One series' stored fit, cached by key. `undefined` means never asked,
 *  `null` means in flight -- the two have to be distinguishable or a
 *  second render would fire a second request for the same series. */
async function ensureSeriesFit(key) {
  if (state.seriesFits[key] !== undefined) return state.seriesFits[key];
  state.seriesFits[key] = null;
  try {
    const qs = key ? `?series=${encodeURIComponent(key)}` : "?series=";
    const data = await api(`/api/files/${state.fileId}/fit/result${qs}`);
    state.seriesFits[key] = (data && data.result) || { error: "no stored result for this series" };
  } catch (err) {
    state.seriesFits[key] = { error: err.message };
  }
  return state.seriesFits[key];
}

/**
 * The series table's TUNE tick: does this series go into the search at
 * 31-33 at all.
 *
 * It is a shortcut for the per-model ticks inside `open`, not a separate
 * flag -- the plan the tuning run reads is per model, and a second
 * per-series switch beside it could disagree with it. Ticking adopts
 * that series' own defaults (the two best scoring rows the fit already
 * proposes); unticking empties its tune list and leaves SCORE alone,
 * since carrying a model says nothing about whether to search it.
 */
async function toggleSeriesTune(key) {
  const plan = state.tunePlan[key] || { tune: [], carry: [] };
  if (plan.tune.length) {
    state.tunePlan[key] = { tune: [], carry: plan.carry };
    if (((state.fitResult && state.fitResult.series_key) || "") === key) state.fitSelected = new Set();
    render();
    return;
  }
  state.busy = true;
  render();
  const fit = await ensureSeriesFit(key);
  state.busy = false;
  if (!fit || fit.error) { render(); return; }
  const rows = (fit.rows || []).filter((r) => !r.failed && !r.is_benchmark);
  const tunable = new Set(rows.filter((r) => r.tunable).map((r) => `${r.model}::${r.variant}`));
  const tune = (fit.pre_ticked || []).filter((k) => tunable.has(k));
  const carry = new Set([...plan.carry, ...tune]);
  if (!plan.carry.length) rows.forEach((r) => carry.add(`${r.model}::${r.variant}`));
  state.tunePlan[key] = { tune, carry: [...carry] };
  if (((state.fitResult && state.fitResult.series_key) || "") === key) {
    state.fitSelected = new Set(tune);
    state.fitCarry = carry;
  }
  render();
}

function togglePooledModelFolds(seriesKey, modelKey) {
  const id = `${seriesKey}|${modelKey}`;
  state.pooledOpenModel = state.pooledOpenModel === id ? null : id;
  render();
}

/** TUNE/SCORE for a model of a series that is NOT the one on screen.
 *  Writes straight into the cross-series plan, which is where the ticks
 *  live anyway -- `fitSelected`/`fitCarry` are only the open series' view
 *  of it, and are kept aligned when that series happens to be this one. */
function togglePooledNestedPick(seriesKey, modelKey, which) {
  const plan = state.tunePlan[seriesKey] || { tune: [], carry: [] };
  const tune = new Set(plan.tune), carry = new Set(plan.carry);
  if (which === "tune") {
    if (tune.has(modelKey)) tune.delete(modelKey);
    else { tune.add(modelKey); carry.add(modelKey); }
  } else if (carry.has(modelKey)) {
    carry.delete(modelKey);
    tune.delete(modelKey);
  } else {
    carry.add(modelKey);
  }
  state.tunePlan[seriesKey] = { tune: [...tune], carry: [...carry] };
  if (((state.fitResult && state.fitResult.series_key) || "") === seriesKey) {
    state.fitSelected = tune;
    state.fitCarry = carry;
  }
  render();
}


/**
 * The cross-series tuning plan, and the run of it.
 *
 * Built by switching series and ticking rows -- the ticks now survive the
 * switch -- so the panel's job is to show what has accumulated and let it
 * be run in one go, rather than a series at a time with a wait between
 * each. Only drawn for a panel: on a single series the footer button
 * below already does exactly this.
 */
/** Pooled boosters ticked for tuning anywhere. One tick means ONE search,
 *  not one per series that ticked it -- so this de-duplicates across the
 *  plan the same way the backend does before it runs. */
function panelSearchVariants() {
  // Only boosters still IN the pool. `dropPooledFromPlan` keeps the plan
  // clean, and this is the second line of defence: a plan entry restored
  // from an earlier fit must not resurrect a search for a model the user
  // has since unticked.
  // Null until the config has been fetched. Filtering against an
  // unloaded config would hide every panel search rather than the ones
  // that were unticked, so an absent config filters nothing.
  const cfg = state.pooledConfig;
  const live = cfg && Array.isArray(cfg.estimators) ? new Set(cfg.estimators) : null;
  return (state.pooledTune || []).filter((v) => !live || live.has(v));
}

/** Step 31's panel card: what a panel search would cover and what it saves.
 *  Drawn beside the per-series plan rather than inside it, because a panel
 *  search is one search over N series and a per-series row is N searches —
 *  listing them together would make a count of "searches" meaningless. */
function renderPanelPlanCard() {
  const variants = panelSearchVariants();
  if (!variants.length) return "";
  const cfg = state.pooledConfig || {};
  const covered = (cfg.series || []).filter((x) => x.in_pool);
  const all = ((state.fitAll || {}).pooled_models) || [];
  const rows = variants.map((v) => {
    const m = all.find((x) => x.variant === v);
    const label = (m && m.label) || v;
    // The budget table rides on a fit result, which is whichever series is
    // loaded. Any of them gives the same number for a pooled booster --
    // the family's budget is not per series.
    const trials = state.fitResult ? tuningTrialCount(state.fitResult, `${GLOBAL_MODEL}::${v}`) : 0;
    return `
      <tbody><tr>
        <td><b>Pooled · ${esc(label)}</b></td>
        <td><span class="mono-note">median of the per-series MASEs</span></td>
        <td><span class="mono-note">${trials || "—"}</span></td>
        <td><span class="mono-note">${covered.length} of ${(cfg.series || []).length} series</span></td>
      </tr></tbody>`;
  }).join("");

  const perTrial = variants.reduce(
    (a, v) => a + (state.fitResult ? tuningTrialCount(state.fitResult, `${GLOBAL_MODEL}::${v}`) : 0), 0);
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Panel searches · ${variants.length}</h3>
          <div class="mono-note">One search per pooled booster, not one per series. Each trial trains the
            model once across the panel and is scored on every series the objective covers.</div>
          <div class="mono-note">${esc(state.panelTuneMethod)} search · ${state.panelTuneTimeout
            ? `${Math.round(state.panelTuneTimeout / 60)} min cap per booster`
            : "no time limit"} — set in the PANEL SEARCH card above, separately from the per-series one.</div>
        </div>
      </div>
      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table">
          <thead><tr><th style="width:220px">Pooled model</th><th style="width:300px">Objective</th>
            <th style="width:110px">Trials</th><th>Scored on</th></tr></thead>
          ${rows}
        </table>
      </div>
      ${renderPanelTuningControls()}
      <div class="mono-note" style="margin-top:6px">Which series the objective covers is the TUNE column
        inside the pooled row at 28–30 — the same ticks. ${covered.length < (cfg.series || []).length
          ? `The ${(cfg.series || []).length - covered.length} unticked series still train the model; they
             just do not count towards the score.` : ""}</div>
      ${perTrial ? `<div class="mono-note" style="margin-top:4px">${perTrial} pooled walk${perTrial === 1 ? "" : "s"}
        in total. Searching the same booster once per series would be
        ${perTrial * Math.max(covered.length, 1)} — one walk per trial is shared across every series at the
        same forecast origin.</div>` : ""}
    </div>`;
}

function renderTunePlanPanel() {
  if ((state.seriesOptions || []).length <= 1) return "";
  const entries = tunePlanEntries();
  const nTune = entries.reduce((a, e) => a + e.tune.length, 0);
  const nScore = entries.reduce((a, e) => a + e.carry.length, 0);

  // The run draws itself on screen 17 now; this card is only the plan.
  if (!entries.length) return "";

  const rows = entries.map((e) => {
    const opt = (state.seriesOptions || []).find((o) => o.key === e.series_key);
    const current = (e.series_key || "") === (state.deSeriesKey || "");
    return `<span class="pill small ${current ? "dark" : ""}" data-action="fit-all-pick" data-series="${esc(e.series_key)}"
             title="open this series">${esc((opt && opt.label) || e.series_key || "(single series)")} · tune ${e.tune.length} · score ${e.carry.length}</span>`;
  }).join(" ");

  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <div class="step-num">TUNING PLAN · ${entries.length} SERIES</div>
          <div class="mono-note">${nTune} model${nTune === 1 ? "" : "s"} to tune · ${nScore} to score on the
            test window. Switch series and tick rows below to add to this; the ticks are kept per series.</div>
        </div>
        <button class="pill dark" data-action="tune-all-start" ${state.busy ? "disabled" : ""}>
          Tune ${nTune}, score ${nScore} across ${entries.length} series →</button>
      </div>
      <div class="pill-row" style="margin-top:8px">${rows}</div>
    </div>`;
}

/** What the batch tuning run concluded, per series. */
function renderTuneAllTable() {
  const all = state.tuneAll;
  if (!all) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const rows = (all.series || []).map((r) => {
    const current = (r.series_key || "") === (state.deSeriesKey || "");
    return `
      <tr class="${current ? "row-current" : ""}" data-action="fit-all-pick" data-series="${esc(r.series_key)}"
          style="cursor:pointer" title="open this series' step 32 table">
        <td>${esc(r.label)}${current ? ' <span class="pill small">showing</span>' : ""}</td>
        <td class="mono-note">${r.tuned_count} tuned · ${r.scored_count} scored</td>
        <td>${r.status === "ok" ? esc(r.winner) : `<span class="mono-note">${esc(r.note || r.status)}</span>`}</td>
        <td class="mono-note">${r.config ? esc(r.config) : "—"}</td>
        <td>${num(r.test_mase, 2)}</td>
        <td>${num(r.test_skill, 2)}</td>
      </tr>`;
  }).join("");
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Tuning across series · ${all.total}</h3>
          <div class="mono-note">${all.completed} completed · ${all.promoted} cleared the promotion gate
            · search method ${esc(all.method)} · click a row to open that series</div>
        </div>
      </div>
      <div class="elig-table-wrap" style="margin-top:8px">
        <table class="elig-table">
          <thead><tr>
            <th>SERIES</th><th>SEARCHED</th><th>PROMOTED</th><th>CONFIG</th>
            <th title="Test-window MASE of the promoted configuration.">TEST MASE</th>
            <th title="1 − MSE / benchmark MSE on the test window, over the points both forecast. Above 0 beats the benchmark.">TEST SKILL</th>
          </tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

/**
 * Step 33's panel card: one gate verdict per pooled booster.
 *
 * Kept apart from the per-series table because the two decide different
 * things. This one asks whether the TUNED pooled configuration replaces the
 * BASE one -- a single answer that applies to every series at once, since
 * there is only one model. Whether that model then beats a given series'
 * local models is a separate, per-series question settled at 34.
 */
function renderPanelTuneTable() {
  const panel = ((state.tuneAll || {}).panel) || [];
  if (!panel.length) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const rows = panel.map((m) => {
    if (m.status !== "ok") {
      return {
        key: POOLED_ROW + m.variant, openable: false, note: m.status,
        cells: [`<b style="color:var(--ink-muted)">Pooled · ${esc(m.label)}</b>`,
                `<span class="mono-note">${esc(m.note || m.status)}</span>`, "—", "—", "—", "—"],
      };
    }
    return {
      key: POOLED_ROW + m.variant,
      cells: [
        `<b>Pooled · ${esc(m.label)}</b>`,
        `${num(m.base_val, 2)} <span class="mono-note">→</span> ${num(m.tuned_val, 2)}`,
        `${num(m.base_test, 2)} <span class="mono-note">→</span> ${num(m.tuned_test, 2)}`,
        `${num(m.base_skill, 2)} <span class="mono-note">→</span> ${num(m.tuned_skill, 2)}`,
        m.promoted
          ? `<span class="pill small">promoted — ${esc(m.gate_note || "")}</span>`
          : `<span class="pill small amber">held back — ${esc(m.gate_note || "")}</span>`,
        `<span class="mono-note">${m.n_covered} series · ${m.n_trials} of ${m.budget_trials || m.n_trials} trials${
          m.stopped_reason && m.stopped_reason !== "completed"
            ? `<br>${esc(m.stopped_reason)}` : ""}</span>`,
      ],
    };
  });
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Tuned pooled results · ${panel.length}</h3>
          <div class="mono-note">One search per booster, scored on the median of the covered series. One
            verdict for one model — promoting it replaces the pooled configuration for <em>every</em>
            series at once, it cannot be promoted for some and not others.</div>
        </div>
      </div>
      ${renderSeriesTable({
        headers: [
          { label: "Pooled model", width: "200px" },
          { label: "VAL base → tuned", width: "155px",
            title: "Median across the covered series, on the validation folds the search ranked trials by." },
          { label: "TEST base → tuned", width: "155px",
            title: "Median across the covered series, on the held-out window, one pass." },
          { label: "TEST SKILL base → tuned", width: "170px",
            title: "Median across the covered series of 1 − MSE / that series' benchmark MSE, on the held-out window." },
          { label: "Gate", wrap: true },
          { label: "Search", width: "150px" },
        ],
        rows,
        openKey: state.openPanelTune,
        action: "panel-tune-open",
        title: "31–33",
        unit: "pooled model",
        renderPanel: (r) => renderPanelTuneBody(r.key.slice(POOLED_ROW.length)),
        footNote: "The gate rule is the one a per-series row gets — <code>tuned &lt; base × margin</code> "
          + "on the test window. Only the number it is applied to is different.",
      })}
    </div>`;
}


/** One panel search, opened: the objective computed in the open, the trials
 *  it ranked, and the test-window pass the gate read. */
function renderPanelTuneBody(variant) {
  const m = (((state.tuneAll || {}).panel) || []).find((x) => x.variant === variant);
  if (!m || m.status !== "ok") {
    return `<div class="banner warn">${esc((m && m.note) || "No panel search for this model.")}</div>`;
  }
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const pct = (a, b) => {
    if (a == null || b == null || !a) return `<span class="mono-note">—</span>`;
    const d = (100 * (b - a)) / a;
    return Math.abs(d) < 0.05
      ? `<span class="mono-note">unchanged</span>`
      : d < 0
        ? `<span class="pill small">${Math.abs(d).toFixed(1)}% better</span>`
        : `<span class="pill small amber">${d.toFixed(1)}% worse</span>`;
  };
  // Which of the covered series is the median, so the number in the header
  // can be traced to a row rather than taken on trust.
  const vals = m.series.map((r) => r.val_tuned).filter((v) => v != null).sort((a, b) => a - b);
  const medianVal = vals.length % 2 ? vals[(vals.length - 1) / 2] : null;

  const objRows = m.series.map((r) => `
    <tbody><tr>
      <td><b>${esc(r.label)}</b></td>
      <td>${num(r.val_base, 2)}</td>
      <td>${num(r.val_tuned, 2)}</td>
      <td>${pct(r.val_base, r.val_tuned)}</td>
      <td><span class="mono-note">yes${r.val_tuned != null && r.val_tuned === medianVal ? " — <b>median</b>" : ""}</span></td>
    </tr></tbody>`).join("")
    + (m.uncovered || []).map((r) => `
    <tbody><tr>
      <td><b style="color:var(--ink-muted)">${esc(r.label)}</b></td>
      <td><span class="mono-note">—</span></td><td><span class="mono-note">—</span></td>
      <td><span class="mono-note">—</span></td>
      <td><span class="pill small amber">unticked — trained on, not scored</span></td>
    </tr></tbody>`).join("");

  const trialRows = (m.trials || []).slice(0, 40).map((t) => {
    const best = t.objective != null && m.tuned_val != null && Math.abs(t.objective - m.tuned_val) < 1e-12;
    return `
      <tbody><tr>
        <td><b>${t.index}</b></td>
        <td style="white-space:normal"><span class="mono-note">${esc(Object.entries(t.params || {}).map(([k, v]) => `${k} ${v}`).join(" · ") || "defaults")}</span></td>
        <td>${best ? `<b>${num(t.objective, 3)}</b>` : num(t.objective, 3)}</td>
        <td style="white-space:normal">${t.index === 0
          ? `<span class="mono-note">ran at 28–30</span>`
          : best ? `<span class="pill small">best</span>` : ""}</td>
      </tr></tbody>`;
  }).join("");

  const testRows = m.series.map((r) => `
    <tbody><tr>
      <td><b>${esc(r.label)}</b></td>
      <td>${num(r.test_base, 2)}</td>
      <td>${num(r.test_tuned, 2)}</td>
      <td>${num(r.skill_base, 2)} <span class="mono-note">→</span> ${num(r.skill_tuned, 2)}</td>
      <td>${r.test_tuned == null ? `<span class="mono-note">—</span>`
        : r.test_tuned < 1 ? `<span class="pill small">beats it</span>`
        : `<span class="pill small amber">loses to it</span>`}</td>
      <td>${pct(r.test_base, r.test_tuned)}</td>
    </tr></tbody>`).join("");

  return `
    <div class="callout-blue">One search, one winning configuration, applied to every series. The rows
      below are what that one configuration scored for each series — not ${m.n_covered} separate searches.</div>

    <div class="op-card" style="margin-top:12px">
      <div class="step-num">THE WINNING TRIAL'S OBJECTIVE</div>
      <div class="elig-table-wrap" style="margin-top:8px">
        <table class="elig-table">
          <thead><tr><th style="width:200px">Series</th><th style="width:110px">VAL base</th>
            <th style="width:110px">VAL tuned</th><th style="width:150px">Change</th>
            <th>In the objective</th></tr></thead>
          ${objRows}
        </table>
      </div>
      <div class="mono-note" style="margin-top:8px">Objective = <b>median</b> of the covered series:
        ${num(m.base_val, 3)} at the base configuration, ${num(m.tuned_val, 3)} at the winning one.
        Each series is scored against <em>its own</em> benchmark first — an unscaled MASE means something
        different on every series, so a median of unscaled numbers would be a median of incomparable things.</div>
      ${(m.series || []).some((r) => r.val_base != null && r.val_tuned != null && r.val_tuned > r.val_base)
        ? `<div class="mono-note" style="margin-top:6px">At least one series got <em>worse</em>. That is the
           honest cost of one configuration serving ${m.n_covered} series, and it is shown rather than
           averaged away.</div>` : ""}
    </div>

    <div class="op-card" style="margin-top:12px">
      <div class="step-num">THE SEARCH · ${esc(m.method)} · ${m.n_trials} TRIALS</div>
      <div class="elig-table-wrap" style="margin-top:8px">
        <table class="elig-table">
          <thead><tr><th style="width:70px">Trial</th><th style="width:520px">Parameters</th>
            <th style="width:110px">Objective</th><th>Note</th></tr></thead>
          ${trialRows}
        </table>
      </div>
      <div class="mono-note" style="margin-top:8px">Trial 0 is the base configuration by construction, so
        "the search found nothing better" is a result it can return rather than a failure to report.
        ${m.stopped_reason ? `Stopped: ${esc(m.stopped_reason)}.` : ""}</div>
    </div>

    <div class="op-card" style="margin-top:12px">
      <div class="step-num">THE TEST WINDOW · ONE PASS</div>
      <div class="elig-table-wrap" style="margin-top:8px">
        <table class="elig-table">
          <thead><tr><th style="width:190px">Series</th><th style="width:110px">TEST base</th>
            <th style="width:110px">TEST tuned</th><th style="width:150px">SKILL base → tuned</th>
            <th style="width:170px">vs benchmark</th>
            <th>Change</th></tr></thead>
          ${testRows}
        </table>
      </div>
      <div class="mono-note" style="margin-top:8px">Median TEST: ${num(m.base_test, 2)} → ${num(m.tuned_test, 2)}.
        ${m.beat_benchmark} of ${m.n_covered} covered series beat their own benchmark.
        ${m.floor_ok
          ? `The median beats it, which is the floor this app applies to a panel model.`
          : `<b>The median loses to it</b>, so the configuration is refused however well the gate reads.`}</div>
      <div class="mono-note" style="margin-top:6px">The floor is the <b>median</b> covered series, not a
        headcount. For an odd number of covered series the two are the same rule; where they differ, the
        model still has to beat each series' own local models at 34 to be used there, so a series it is
        bad at loses locally rather than sinking the configuration for the rest.</div>
    </div>`;
}


/**
 * One series' fit, as the dialog shows it.
 *
 * Four branches that must not share a spinner: a run in flight, nothing
 * fitted yet, a fallback (no model was eligible), and a real result.
 * Unchanged from when this was the whole screen -- what changed is that
 * it is now the CONTENT of a row rather than a card under a dropdown,
 * so the series picker it used to carry is gone: the table is the picker.
 */
function fitSeriesBody() {
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  if (!state.fitResult) {
    const p = state.fitProgress;
    const pct = p && p.total ? Math.round((100 * p.current) / p.total) : 0;
    const running = !!(state.fitJobId || state.fitAllJobId);
    if (running) {
      return `
        <div class="card">
          ${phaseBreadcrumb("G")}
          <h2 class="dv" style="margin:0">Fit & validate · ${esc(current.label)}</h2>
          <div class="callout-blue">Fitting every shortlisted model across several rolling-origin folds — this runs in the background and can take a little while.</div>
          ${state.fitJobId ? `<div class="spinner-line">${p ? esc(p.message) : "starting…"} ${p && p.total ? `(${p.current}/${p.total} · ${pct}%)` : ""}</div>` : ""}
          ${state.fitJobId ? stepElapsedNote(state.fitTiming) : `<div class="mono-note">the all-series run above covers this series too</div>`}
        </div>`;
    }
    // Nothing is running and there is no result. Two different reasons,
    // and they must not share a spinner: either the batch tried this
    // series and it produced nothing, or nothing has been run for it yet.
    const batchRow = state.fitAll
      ? (state.fitAll.series || []).find((r) => (r.series_key || "") === (state.deSeriesKey || ""))
      : null;
    const refused = batchRow && batchRow.status !== "ok";
    return `
      <div class="card">
        ${phaseBreadcrumb("G")}
        <div class="title-row">
          <h2 class="dv" style="margin:0">Fit & validate · ${esc(current.label)}</h2>
          </div>
        ${refused
          ? `<div class="banner warn">No result for this series — ${esc(batchRow.note || "it produced nothing")}</div>`
          : `<div class="callout-blue">Nothing has been fitted for this series yet. Train every series at once
              with the control above, or fit this one on its own.</div>`}
        <div class="foot-row">
          <button class="pill ghost" data-action="back-to-13">← Back</button>
          <button class="pill dark" data-action="fit-retry-series" ${state.busy ? "disabled" : ""}>
            ${refused ? "Fit this series on its own anyway"
              : runShape() === "pooled" ? "Forecast this series only" : "Fit this series only"}</button>
        </div>
      </div>`;
  }

  const fit = state.fitResult;
  if (fit.is_fallback) {
    const fc = fit.fallback;
    return `
      <div class="card">
        ${phaseBreadcrumb("G")}
        <h2 class="dv" style="margin:0">Fit & validate · ${esc(current.label)}</h2>
        <div class="banner error"><span class="banner-title">no_model_eligible</span><br>${esc(fit.note)}</div>
        <div class="step-card">
          <div class="step-num">FALLBACK FORECAST</div>
          <div class="mono-note">mean: ${fc.mean.map((v) => v.toFixed(2)).join(", ")}</div>
          <div class="mono-note">80% interval: [${fc.lower.map((v) => v.toFixed(2)).join(", ")}] – [${fc.upper.map((v) => v.toFixed(2)).join(", ")}]</div>
        </div>
        <div class="foot-row">
          <button class="pill ghost" data-action="back-to-13">← Back</button>
          <button class="pill dark" data-action="fit-continue">To summary →</button>
        </div>
      </div>`;
  }

  const flaggedRows = localRows(fit.rows).filter((r) => !r.failed && r.caveats && r.caveats.length);
  // The Ensemble tick stands for its members; only members are tuned.
  const nSelected = state.fitSelected ? [...state.fitSelected].filter((k) => k !== "Ensemble::weighted").length : 0;
  const nScorable = localRows(fit.rows).filter((r) => !r.failed && !r.is_benchmark).length;
  const nCarried = state.fitCarry ? state.fitCarry.size : 0;

  const rowsAll = localRows(fit.rows);
  const scored = rowsAll.filter((r) => !r.failed && !r.is_benchmark && r.mase != null);
  const best = scored.slice().sort((a, b) => a.mase - b.mase)[0];
  const isLayerRow = (r) => r.model === "Ensemble" || /hybrid/i.test(r.variant || "");
  const bestStd = scored.filter((r) => !isLayerRow(r)).sort((a, b) => a.mase - b.mase)[0];
  const beat = scored.filter((r) => r.mase < 1).length;
  const sub = `${fit.n_folds} rolling-origin folds · strategy ${esc(fit.forecast_strategy)} · h ${fit.horizon} · m ${fit.seasonal_period} · sorted by MASE`;
  const warnings = `${(fit.warnings || []).length ? `
      <div class="banner warn">${fit.warnings.map((w) => `<div>${esc(w)}</div>`).join("")}</div>` : ""}
      ${flaggedRows.length ? `
      <div class="banner warn">Caveats flagged, not left for you to spot:<br>
        ${flaggedRows.map((r) => `<span class="pill small">${esc(r.model)} · ${r.caveats.join(", ")}</span>`).join(" ")}
      </div>` : ""}`;
  const table = `<div class="elig-table-wrap tw">
        <table class="elig-table fit-table">
          <thead><tr>
            <th title="Spend a hyperparameter search on this model. Implies SELECT.">Tune</th>
            <th title="Score this model on the validation folds and the held-out test window. Unticked rows are not fitted again and do not appear at step 32.">Select</th>
            <th>Model · variant</th><th title="Scaled against the benchmark: 1.00 IS the benchmark, below 1 beats it, above 1 loses to it.">MASE</th><th>MAE</th><th>RMSE</th><th>MAPE%</th>
            <th>sMAPE%</th><th>Skill</th><th>Bias%</th><th>Cov95</th><th title="How many folds this model beat the benchmark in. A win count, not the number of folds it was scored on.">Fold wins</th><th>Caveats</th><th>Result</th>
          </tr></thead>
          <tbody>${rowsAll.map((r) => renderFitRow(r, fit.folds || [])).join("")}</tbody>
        </table>
      </div>`;
  const roles = `<ul class="checks">${METRIC_ROLES.map((m) => `<li class="ck"><div><div class="ck-title">${esc(m.name)}</div><div class="ck-sub">${esc(m.role)}</div></div></li>`).join("")}</ul>`;
  const mapeNote = `<div class="sub">MAPE is undefined at y=0 and explodes near it; asymmetric, so optimising it biases forecasts low. Dropped entirely on intermittent/lumpy series.</div>
          <div class="sub" style="margin-top:6px">R² (skill vs. benchmark) can be negative — that's informative, not an error. Never a ranking metric.</div>
          ${rowsAll.some((r) => r.low_evidence) ? `
          <div class="sub" style="margin-top:6px">Skill and Cov95 read <b>suppressed</b> here: each fold scores
            ${Math.min(...rowsAll.filter((r) => r.low_evidence).map((r) => r.points_per_fold))} points, under the
            ${fit.low_evidence_points}-point threshold. MASE, MAE and RMSE are reported and are what the ranking uses.</div>` : ""}`;
  const tickLine = `${nSelected} of ${rowsAll.filter((r) => r.tunable && !r.is_benchmark).length} tunable models ticked to <b>tune</b>; ${nCarried} of ${nScorable} ticked to <b>select</b>. Tuning none is valid — every selected model is still scored on the test window.`;
  const back = `<button class="pill ghost" data-action="back-to-13">← Back</button>`;
  const fwd = `${state.tuneResult ? `<button class="pill" data-action="view-tuning">Open this series' results →</button>` : ""}
        <button class="pill dark" data-action="start-tuning" ${state.busy || !nCarried ? "disabled" : ""}
                ${!nCarried ? 'title="Select at least one model — the test window has nothing to score otherwise."' : ""}>${
          !nCarried ? "Select a model →" : nSelected ? `Tune ${nSelected}, score ${nCarried} →` : `Score ${nCarried} model${nCarried === 1 ? "" : "s"} →`}</button>`;

  if (isPanel()) {
    // Inside the per-series dialog: the same pieces, as one compact card.
    return `
    <div class="card">
      <div class="title-row">
        <div>
          <h2 class="dv" style="margin:0">Fit & validate · ${esc(current.label)}</h2>
          <div class="mono-note">${sub}</div>
        </div>
      </div>
      ${warnings}
      ${table}
      ${renderEnsemblePanel(fit)}
      <div class="pill-row" style="margin-top:10px"><span class="subtle">${tickLine}</span></div>
      ${nSelected ? renderTuningControls(fit) : ""}
      <div class="foot-row">${back}<div class="pill-row">${fwd}</div></div>
    </div>`;
  }
  return `
    ${pageHead({ title: "Validation leaderboard",
      lede: "Every selected model is walked forward over the validation folds. MASE below 1 beats the seasonal-naive benchmark; the test window stays untouched until Tune & gate.",
      meta: `<div class="page-meta">${esc(current.label)} · ${sub}</div>` })}
    ${kpiStrip([
      best ? { label: "Best model", value: best.mase.toFixed(2), tone: best.mase < 1 ? "good" : "warn", sub: `${esc(best.model)}${best.variant ? " · " + esc(best.variant) : ""}` } : null,
      bestStd ? { label: "Best standard model", value: bestStd.mase.toFixed(2), sub: `${esc(bestStd.model)}${bestStd.variant ? " · " + esc(bestStd.variant) : ""}` } : null,
      { label: "Beat the benchmark", value: `${beat} / ${scored.length}`, sub: "MASE below 1.00" },
      { label: "Carried to the test window", value: `${nCarried}`, sub: `${nSelected} to tune` },
    ])}
    ${warnings}
    ${panel(`${current.label} · ${rowsAll.length} models`, table, { flush: true, extra: `<span>sorted by MASE</span>` })}
    ${renderEnsemblePanel(fit)}
    ${nSelected ? panel("Tuning", renderTuningControls(fit)) : ""}
    <div class="panel-row">
      ${panel("Metric roles", roles)}${panel("MAPE / R² — report, don't rank", mapeNote)}
      <div class="note-box"><b>Standard models stay visible.</b> Rows from layers (hybrid, ensemble) compete beside their plain versions, so you can compare before choosing.</div>
    </div>
    ${pageFoot(back, fwd, tickLine)}
  `;
}

// The families that train one model PER HORIZON STEP under the direct
// strategy, which is what the cost estimate has to multiply by.
const ML_FAMILIES = new Set(["Linear/Ridge/Lasso", "RandomForest", "XGBoost",
                             "LightGBM", "CatBoost", GLOBAL_MODEL]);


/**
 * Steps 28-30.
 *
 * The cross-series table is a RESULT, so it is only drawn once there is
 * a result. Before the batch, and while it is running, every row would
 * read "not fitted yet" and every `open` would lead to an empty fit --
 * a list of the series restating a choice already made on the gate at
 * 19-21, at the moment there is nothing to compare. So the screen holds
 * the single-series shape a non-panel file has always had until the run
 * finishes, and becomes the table when the numbers arrive.
 */
/**
 * A series' own models, with the pooled one taken out.
 *
 * The pooled model is not this series' model: it is one estimator across
 * the whole pool, with its own table, its own ticks and its own verdict.
 * Listing it inside a series' table put the same model in two places with
 * two sets of controls, and invited the comparison the tables are kept
 * apart to stop making -- which is what the head-to-head table is for.
 * On a single-series file there is no pool and nothing to take out.
 */
/**
 * Layer L2 (step 30.5): the blend's members and weights, under the step 30
 * table. Members are automatic until the user ticks; every change is
 * re-solved on the server from stored validation forecasts, no refit.
 */
function renderEnsemblePanel(fit) {
  const row = (fit.rows || []).find((r) => r.model === "Ensemble");
  if (!row) return "";
  const e = row.ensemble || {};
  const weights = e.weights || {};
  const members = new Set(e.members || []);
  const left = Object.fromEntries((e.left_out || []).map((x) => [x.key, x.reason]));
  const pct = (v) => `${Math.round(v * 100)}%`;
  const lines = (e.candidates || []).map((k) => {
    const w = weights[k] || 0;
    const on = members.has(k);
    const m = (e.member_mase || {})[k];
    return `
      <tr${on ? "" : ' class="ens-off"'}>
        <td><input type="checkbox" class="elig-checkbox" data-action="ens-toggle" data-key="${esc(k)}"
                   aria-label="Use ${esc(k)} in the ensemble" ${on ? "checked" : ""} ${state.busy ? "disabled" : ""}></td>
        <td><b>${esc(k.replace("::", " · "))}</b>${!on && left[k] ? `<br><span class="mono-note">${esc(left[k])}</span>` : ""}${
          on && (e.unused_members || []).includes(k) ? `<br><span class="mono-note">not used by the optimiser (0%) — it does not help this blend</span>` : ""}</td>
        <td>${m != null ? m.toFixed(2) : "—"}</td>
        <td style="min-width:200px">
          <div class="ens-bar"><span style="width:${Math.round(w * 100)}%"></span></div>
        </td>
        <td class="mono-note">${on && w ? pct(w) : "—"}</td>
      </tr>`;
  }).join("");
  const head = row.failed
    ? `<div class="banner warn">${esc(row.error || "No ensemble")}</div>`
    : `<div class="mono-note">Ensemble MASE <b>${row.mase != null ? row.mase.toFixed(2) : "—"}</b>
         vs best member ${esc((e.best_member || "").replace("::", " · "))} <b>${e.best_member_mase != null ? e.best_member_mase.toFixed(2) : "—"}</b>
         on the same points · ${esc((row.caveats || [])[0] || "")}</div>`;
  return `
    <div class="card" style="margin-top:14px">
      <div class="title-row">
        <div>
          <h3 style="margin:0">30.5 · Combine models <span class="mono-note">(layer L2 · ${e.auto ? "automatic members" : "your pick"})</span></h3>
          ${head}
        </div>
        ${e.auto ? "" : `<button class="pill ghost" data-action="ens-auto" ${state.busy ? "disabled" : ""}>Back to automatic</button>`}
      </div>
      ${renderEnsembleMethods(e)}
      <div class="elig-table-wrap"><table class="elig-table">
        <thead><tr><th>Use</th><th>Model</th><th>Own MASE (same points)</th><th>Weight</th><th></th></tr></thead>
        <tbody>${lines}</tbody>
      </table></div>
      <div class="subtle" style="margin-top:8px">Untick or tick a model and the weights are re-solved from the stored validation forecasts — nothing is refitted. The Ensemble row then competes at step 32 like any other model.</div>
    </div>`;
}

/**
 * How the weights are set. All three methods are scored with the same
 * honest rule (weights from earlier folds only); "Best of 3" ships the
 * lowest, ties going to the simpler one. The scores are shown so the
 * choice can be checked, and any method can be pinned instead.
 */
function renderEnsembleMethods(e) {
  const scores = e.method_scores || {};
  if (!Object.keys(scores).length) return "";
  const labels = e.method_labels || {};
  const requested = e.method_requested || "auto";
  const btn = (value, label, extra = "") => `
    <button class="pill${requested === value ? " dark" : " ghost"}" data-action="ens-method" data-method="${value}"
            aria-pressed="${requested === value}" ${state.busy ? "disabled" : ""}>${label}${extra}</button>`;
  const score = (m) => (scores[m] != null ? scores[m].toFixed(2) : "—");
  return `
    <div class="pill-row" style="margin:10px 0" role="group" aria-label="Weighting method">
      <span class="mono-note">Weights:</span>
      ${btn("auto", "Best of 3")}
      ${(e.methods || []).map((m) => btn(m, esc(labels[m] || m),
        ` <span class="pill-score">${score(m)}${e.method === m ? " ✓" : ""}</span>`)).join("")}
    </div>
    <div class="mono-note">Each method's honest MASE (weights learned only from earlier folds; lower is better).
      ${e.method_auto ? `Best of 3 picked <b>${esc(labels[e.method] || e.method)}</b>; a near-tie goes to the simpler method.`
                       : `Pinned to <b>${esc(labels[e.method] || e.method)}</b>.`}</div>`;
}

async function setEnsembleMembers(members) {
  return updateEnsemble({ members });
}

async function updateEnsemble(change) {
  const fit = state.fitResult;
  if (!fit) return;
  state.busy = true;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/ensemble`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: fit.series_key || "", ...change }),
    });
    applyFitResult(data.result);
    state.fitResult = data.result;
    state.tuneResult = null;
    // A blend that no longer beats its best member is not carried to step
    // 32 by default -- the same rule as on first load, applied after every
    // change. The user can still tick it back.
    const ensRow = (data.result.rows || []).find((r) => r.model === "Ensemble");
    if (ensRow && state.fitCarry) {
      const key = "Ensemble::weighted";
      if (ensRow.failed || ensRow.no_gain) state.fitCarry.delete(key); else state.fitCarry.add(key);
      saveTickPlan();
    }
  } catch (err) {
    state.fatalError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

function localRows(rows) {
  return (rows || []).filter((r) => !isPanel() || r.model !== GLOBAL_MODEL);
}

function renderScreen16() {
  if (!isPanel()) return renderFitAllControl() + fitSeriesBody();
  const head = pageHead({ title: state.fitAll ? "Validation results" : "Train models",
    lede: state.fitAll
      ? "Every series was walked forward over its validation folds. Open a series for its full leaderboard; tick what goes on to tuning and the test window."
      : "Fits every model chosen at eligibility, inside every fold. Seasonal naive is always fitted as the benchmark that MASE is measured against." });
  // The plan stays here -- this is where the ticks are made. The run and
  // its results moved to their own screen, so a half-hour search no longer
  // happens underneath three tables about something else.
  const tail = renderTunePlanPanel() + renderPanelPlanCard();
  // The batch controls sit ABOVE the table: deciding what to run comes
  // before reading what a run produced.
  if (state.fitAll) {
    return head + renderFitAllControl()
      + renderFitAllTable(fitSeriesBody)
      + renderPooledResultsTable()
      + renderHeadToHeadTable()
      + renderHierarchyCard()
      + tail;
  }
  // Before a run and while one is running the screen is a single card:
  // the invitation, then the progress. Nothing else has anything in it.
  return head + renderFitAllControl() + tail;
}

function fit1StrategyNote(t) {
  // The usual reason a search runs out of time: the direct strategy fits
  // one model per horizon step, so a long horizon makes each trial huge.
  const fit = state.fitResult;
  if (!fit || fit.forecast_strategy !== "direct" || !(fit.horizon > 12)) return "";
  // Measured: recursive is roughly 1.6x faster here, not the order of
  // magnitude "trains one model instead" implies -- it still rebuilds
  // features once per step, and that dominates. Raising or removing the
  // time limit is the bigger lever.
  return `. Each trial trains one model per horizon step (h=${fit.horizon}) under the direct strategy, which is what exhausts the time budget — the recursive strategy is about 1.6x faster, so raising or removing the time limit is the larger lever`;
}

/** Must mirror ingest/tuning.tuning_family: the pooled rows share one
 *  family name and differ by booster, so a flat family lookup reported
 *  every one of them as costing zero trials. */
const POOLED_TUNING_FAMILY = { xgboost: "XGBoost", lightgbm: "LightGBM", catboost: "CatBoost" };

function tuningFamily(key) {
  const [model, variant] = String(key).split("::");
  return model === GLOBAL_MODEL ? (POOLED_TUNING_FAMILY[variant] || model) : model;
}

function tuningTrialCount(fit, key) {
  const b = fit.tuning_budget || {};
  const family = tuningFamily(key);
  return state.tuneMethod === "grid"
    ? (b.grid_sizes || {})[family] || (b.max_trials || {})[family] || 0
    : (b.max_trials || {})[family] || 0;
}

function tuningCostLabel(fit) {
  // "Cost shown first", and it has to count what actually runs.
  //
  // Scoring one trial on one fold is not one training: it is a
  // rolling-origin WALK over that fold's validation window, refitting at
  // every origin -- ceil(eval/h) of them -- and the direct strategy
  // trains h models at each origin on top of that. Counting
  // trials × folds × h missed the walk entirely and understated
  // RandomForest at h=1 by 60x: the screen said 60 model fits where the
  // real number, measured, is 3,600 (~30 min). It also sat below the
  // 3,000 threshold that triggers the "this will stop early" warning, so
  // the one guard against exactly this said nothing.
  const innerFolds = (fit.tuning_budget || {}).inner_folds || fit.n_folds;
  const h = Math.max(1, fit.horizon || 1);
  const folds = fit.folds || [];
  const evalSize = (folds.length && folds[folds.length - 1].validate_periods) || h;
  const origins = Math.ceil(evalSize / h);
  // origins × h collapses to eval_size for the direct strategy -- one
  // training per period scored, whatever the horizon.
  const direct = fit.forecast_strategy === "direct";
  let trials = 0;
  let trainings = 0;
  (state.fitSelected || new Set()).forEach((key) => {
    const family = key.split("::")[0];
    const t = tuningTrialCount(fit, key);
    trials += t;
    const perFold = ML_FAMILIES.has(family) && direct ? origins * h : origins;
    trainings += t * innerFolds * perFold;
  });
  if (!trials) return "cost unknown";
  const capped = state.tuneTimeout
    ? ` — capped at ${Math.round(state.tuneTimeout / 60)} min per model, so a search this size will stop early`
    : " — no time limit, so this runs to completion";
  return `${state.tuneMethod === "grid" ? "grid: " : ""}${trials} trials × ${innerFolds} folds × `
    + `${origins} rolling origin${origins === 1 ? "" : "s"} ≈ ${trainings.toLocaleString()} model fits`
    + `${trainings > 1000 ? capped : ""}`;
}

function renderTuningControls(fit) {
  const methods = ((fit.tuning_budget || {}).methods) || ["random", "grid", "optuna"];
  const timeouts = [
    { v: 600, label: "10 min" },
    { v: 1800, label: "30 min" },
    { v: 0, label: "no limit" },
  ];
  return `
    <div class="step-card" style="margin-top:10px">
      <div class="step-num">31 · SEARCH</div>
      <div class="pill-row">
        ${methods.map((mth) => `<span class="pill small ${state.tuneMethod === mth ? "dark" : ""}" data-action="tune-method" data-value="${mth}">${mth}</span>`).join("")}
        <span class="subtle">·</span>
        ${timeouts.map((t) => `<span class="pill small ${state.tuneTimeout === t.v ? "dark" : ""}" data-action="tune-timeout" data-value="${t.v}">${t.label}</span>`).join("")}
      </div>
      <div class="mono-note">Random samples the space blindly. Grid enumerates every combination, so it is the slower option, not the faster one. Optuna (TPE) conditions each draw on what the earlier ones scored, which usually finds a better configuration in the same number of trials — the search spaces are identical, so the comparison is about the search and not about one of them getting a bigger box to look in. All three put the base configuration first, so the tuner can still only match or beat it.</div>
      <div class="mono-note">${esc(tuningCostLabel(fit))}</div>
    </div>`;
}

/**
 * The panel search's own budget.
 *
 * Shown only when there is a panel search to budget for. It is separate
 * because the unit of work is: a per-series trial fits one model over one
 * series' rolling origins, while a panel trial fits one model over EVERY
 * covered series at every origin. Under one shared cap the per-series
 * searches finished and the panel search stopped at two trials out of
 * thirty, reported as "2 trials" with nothing saying the budget rather
 * than the space was what ran out.
 */
function renderPanelTuningControls() {
  const variants = panelSearchVariants();
  if (!variants.length) return "";
  const methods = ((state.fitResult || {}).tuning_budget || {}).methods
    || ["random", "grid", "optuna"];
  const timeouts = [
    { v: 1800, label: "30 min" },
    { v: 3600, label: "60 min" },
    { v: 7200, label: "2 hours" },
    { v: 0, label: "no limit" },
  ];
  return `
    <div class="step-card" style="margin-top:10px">
      <div class="step-num">31 · PANEL SEARCH · ${variants.length} POOLED MODEL${variants.length === 1 ? "" : "S"}</div>
      <div class="pill-row">
        ${methods.map((mth) => `<span class="pill small ${state.panelTuneMethod === mth ? "dark" : ""}" data-action="panel-tune-method" data-value="${mth}">${mth}</span>`).join("")}
        <span class="subtle">·</span>
        ${timeouts.map((t) => `<span class="pill small ${state.panelTuneTimeout === t.v ? "dark" : ""}" data-action="panel-tune-timeout" data-value="${t.v}">${t.label}</span>`).join("")}
      </div>
      <div class="mono-note">One trial here trains the pooled model once at every rolling origin and
        scores it on every covered series — the work a per-series trial does, multiplied by the panel.
        A cap that a per-series search never reaches will stop this one after a handful of trials, and
        a search that stopped on the clock says so in its row rather than looking like a small space.</div>
    </div>`;
}

// ---------------------------------------------------------------- step 31
function fmtParams(params) {
  return Object.entries(params || {})
    .map(([k, v]) => `${k}=${v === null ? "None" : v}`)
    .join(" · ");
}

/**
 * Steps 31-33 for a panel: the run, then the results, on their own screen.
 *
 * Three tables again, for the same reason 28-30 has three: what each
 * series' own search produced, what the panel search produced, and -- only
 * where both exist -- which of the two actually ships.
 */
function renderPanelTuneScreen() {
  const all = state.tuneAll;
  if (!all) {
    const p = state.tuneAllProgress;
    const pct = p && p.total ? Math.round((100 * p.current) / p.total) : 0;
    const n = tunePlanEntries().length;
    const panels = panelSearchVariants().length;
    return `
      ${pageHead({ title: "Hyperparameter tuning",
        lede: "Searching only the models you selected, scored on the validation folds — never the test window. The base configuration is always trial 0, so the search can only match or beat it.",
        meta: `<div class="page-meta">${n} series${panels ? ` · ${panels} panel model${panels === 1 ? "" : "s"}` : ""}</div>` })}
      <div class="panel">
        ${p && p.total ? `<div class="progress" style="margin:0 0 12px"><i style="width:${pct}%"></i></div>` : ""}
        <div class="spinner-line">${p ? esc(p.message) : "starting…"} ${p && p.total ? `(${p.current}/${p.total} · ${pct}%)` : ""}</div>
        ${stepElapsedNote(state.tuneAllTiming)}
        <div class="mono-note">${panels
          ? `Per-series searches run first, then the panel searches — one search per pooled booster across
             every covered series at once.`
          : `Each series uses the same folds and the same promotion gate as running it on its own.`}
          A search is a whole rolling walk per trial, so this is the longest thing the app does.</div>
      </div>`;
  }
  return pageHead({ title: "Tuning results",
      lede: "Base against tuned for every series, on validation. The promotion gate on the test window comes next." })
    + renderTunedSeriesTable() + renderPanelTuneTable() + renderTunedHeadToHead()
    + pageFoot(`<button class="pill ghost" data-action="tune-back-to-fit">← Back to fitting</button>`,
      `<button class="pill dark" data-action="to-gate">To the test window →</button>`);
}


/** Step 33 per series: base against tuned, and what the gate said. `open`
 *  raises that series' full table -- which is what the old `showing` pill
 *  implied and never reached. */
function renderTunedSeriesTable(forward = "") {
  const all = state.tuneAll;
  if (!all) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const pair = (a, b) => (a == null && b == null
    ? "—"
    : `${num(a, 2)} <span class="mono-note">→</span> ${num(b, 2)}`);
  const rows = (all.series || []).map((r) => {
    if (r.status !== "ok") {
      return {
        key: r.series_key, openable: false, note: "not in this run",
        cells: [`<b style="color:var(--ink-muted)">${esc(r.label)}</b>`,
                `<span class="pill small amber">${esc(r.note || r.status)}</span>`,
                "—", "—", "—", "—"],
      };
    }
    return {
      key: r.series_key,
      cells: [
        `<b>${esc(r.label)}</b>`,
        `<span class="mono-note">${r.tuned_count} tuned · ${r.scored_count} scored</span>`,
        `${esc(r.winner || "—")} ${r.config === "tuned"
          ? `<span class="pill small">tuned</span>`
          : `<span class="pill small amber">base kept</span>`}`,
        pair(r.val_base, r.val_tuned),
        pair(r.test_base, r.test_tuned),
        r.gate_note
          ? (r.gate_promoted
              ? `<span class="pill small">promoted · ${esc(r.gate_note)}</span>`
              : `<span class="pill small amber">held back · ${esc(r.gate_note)}</span>`)
          : `<span class="mono-note">nothing searched</span>`,
      ],
    };
  });
  const searched = (all.series || []).filter((r) => r.status === "ok").length;
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Tuned series results · ${searched}</h3>
          <div class="mono-note">${all.completed} searched · ${all.promoted} cleared the promotion gate ·
            method ${esc(all.method)}. Each series against its own test window, scored once.</div>
        </div>
        <span class="pill small" data-action="tune-all-start" ${state.busy ? "disabled" : ""}>re-run</span>
      </div>
      ${renderSeriesTable({
        headers: [
          { label: "Series", width: "170px" },
          { label: "Searched", width: "140px" },
          { label: "Promoted", width: "200px" },
          { label: "VAL base → tuned", width: "145px",
            title: "The folds the search ranked trials by. Never the test window." },
          { label: "TEST base → tuned", width: "145px",
            title: "The held-out window, scored once after the search finished." },
          { label: "Gate" },
        ],
        rows,
        openKey: openSeriesFor(state.screen),
        action: "tuned-series-open",
        title: "31–33",
        forward,
        renderPanel: (r) => ((r.key === (state.deSeriesKey || "") && state.tuneResult)
          ? tuneSeriesBody()
          : `<span class="spinner-line">loading ${esc(seriesLabelFor(r.key))}…</span>`),
        footNote: "The gate promotes a tuned configuration only when it beats its own base by the "
          + "margin on held-out data. A row reading <b>base kept</b> was searched and the search did "
          + "not earn its place.",
      })}
    </div>`;
}


/** Head to head after the gate: what each side SHIPS, not what each search
 *  found. A series whose tuned config was held back ships its base one, and
 *  that is the number that belongs in a comparison. */
function renderTunedHeadToHead() {
  const h = (state.tuneAll || {}).head_to_head;
  if (!h || !(h.rows || []).length) return "";
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const total = (state.seriesOptions || []).length;
  const rows = h.rows.map((r) => `
    <tbody><tr>
      <td><b>${esc(r.label)}</b></td>
      <td>${esc(r.local_model || "—")} <span class="mono-note">${esc(r.local_config || "")}</span></td>
      <td class="${r.winner === "local" ? "ok" : ""}">${num(r.local_mase, 2)}</td>
      <td>${esc(`Pooled · ${r.pooled_label}`)} <span class="mono-note">${esc(r.pooled_config || "")}</span></td>
      <td class="${r.winner === "pooled" ? "ok" : ""}">${num(r.pooled_mase, 2)}</td>
      <td>${r.winner === "pooled"
        ? `<span class="pill small">pooled</span>`
        : `<span class="pill small amber">local</span>`}</td>
      <td><span class="mono-note">${r.margin_pct != null ? `${r.margin_pct}% lower MASE` : "—"}</span></td>
    </tr></tbody>`).join("");
  const n = (h.excluded || []).length;
  return `
    <div class="card" style="margin-bottom:12px">
      <div class="title-row">
        <div>
          <h3 class="dv" style="margin:0">Head to head · tuned · ${h.rows.length} of ${total} series</h3>
          <div class="mono-note">What each side actually ships after the gate: the configuration promoted
            for that series against the one promoted for the panel. Both on the same test window.</div>
        </div>
      </div>
      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table">
          <thead><tr>
            <th style="width:180px">Series</th><th style="width:220px">Local promoted</th>
            <th style="width:90px">Local</th><th style="width:200px">Pooled promoted</th>
            <th style="width:90px">Pooled</th><th style="width:120px">Better</th><th>Margin</th>
          </tr></thead>
          ${rows}
        </table>
      </div>
      <div class="mono-note" style="margin-top:6px"><b>Local won ${h.local_wins} of ${h.rows.length} ·
        pooled won ${h.pooled_wins} of ${h.rows.length}.</b>${n
          ? ` ${n} series ${n === 1 ? "has" : "have"} no tuned result on both sides and ${n === 1 ? "is" : "are"} not listed.`
          : ""} This table decides nothing — which configuration a series ships is the choice at 34.</div>
    </div>`;
}


function renderScreen17() {
  // A panel run owns this screen outright: its progress, then its three
  // result tables. The single-series branch below is untouched.
  if (state.tuneAllJobId || state.tuneAll) return renderPanelTuneScreen();
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  if (!state.tuneResult) {
    const p = state.tuneProgress;
    const pct = p && p.total ? Math.round((100 * p.current) / p.total) : 0;
    return `
      ${pageHead({ title: "Hyperparameter tuning", lede: "Searching only the models you selected, scored on the validation folds — never the test window. The base configuration is always trial 0, so the search can only match or beat it.",
        meta: `<div class="page-meta">${esc(current.label)}</div>` })}
      ${panel("Searching", `<div class="spinner-line">${p ? esc(p.message) : "starting…"} ${p && p.total ? `(${p.current}/${p.total} · ${pct}%)` : ""}</div>
        ${p && p.total ? `<div class="progress"><i style="width:${pct}%"></i></div>` : ""}
        ${stepElapsedNote(state.fitTiming)}`)}`;
  }
  return tuneSeriesBody();
}


/** Step 33 for ONE series. Factored out so the panel results table can
 *  show it behind `open` -- the row used to mark itself `showing` and
 *  lead nowhere, because this lived inside a screen render. */
function tuneSeriesBody() {
  if (!state.tuneResult) return `<span class="spinner-line">loading this series’ search…</span>`;
  // `current` was a local of renderScreen17 before this body was lifted
  // out of it. Splitting a function at a line offset parses cleanly and
  // still loses the scope -- the page threw "current is not defined" and
  // the dialog never drew.
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey)
    || (state.seriesOptions || [])[0] || { label: "(single series)" };

  const t = state.tuneResult;
  const tunedRows = t.rows.filter((r) => r.tuned);

  const outcomes = tunedRows.length ? `
    <div class="elig-table-wrap" style="margin-top:10px">
      <table class="elig-table fit-table">
        <thead><tr>
          <th>MODEL</th><th>TRIALS</th><th>BASE (val)</th><th>BEST (val)</th><th>MEDIAN</th><th>SPREAD</th><th>BEST PARAMS</th>
        </tr></thead>
        <tbody>
          ${tunedRows.map((r) => {
            const d = r.tuned;
            return `
              <tr class="${d.wide_spread ? "elig-degraded" : "elig-eligible"}">
                <td><b>${esc(r.model)}</b> · ${esc(r.variant)}${d.stopped_reason && d.stopped_reason !== "completed" ? `<br><span class="mono-note">${esc(d.stopped_reason)}</span>` : ""}</td>
                <td>${d.n_scored}/${d.n_trials}${d.budget_trials && d.n_trials < d.budget_trials ? ` <span class="mono-note">of ${d.budget_trials}</span>` : ""}</td>
                <td>${d.base_val_mase != null ? d.base_val_mase.toFixed(3) : "—"}</td>
                <td>${d.val_mase != null ? d.val_mase.toFixed(3) : "—"}</td>
                <td>${d.median_val_mase != null ? d.median_val_mase.toFixed(3) : "—"}</td>
                <td>${d.spread_ratio != null ? d.spread_ratio.toFixed(2) : "—"}${d.wide_spread ? " ⚠" : ""}</td>
                <td class="mono-note" style="white-space:normal">${esc(fmtParams(d.best_params))}</td>
              </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>
    ${tunedRows.some((r) => r.tuned.wide_spread) ? `
      <div class="banner warn">Wide trial spread on ${tunedRows.filter((r) => r.tuned.wide_spread).map((r) => esc(r.model)).join(", ")} — a best trial far ahead of the median found a lucky corner rather than a better region. The promotion gate requires a ${((1 - t.wide_spread_margin) * 100).toFixed(0)}% margin for these instead of ${((1 - t.promotion_margin) * 100).toFixed(0)}%.</div>` : ""}
    ${tunedRows.filter((r) => r.tuned.budget_trials && r.tuned.n_trials < r.tuned.budget_trials).map((r) => `
      <div class="banner warn">${esc(r.model)} searched only ${r.tuned.n_trials} of its ${r.tuned.budget_trials}-trial budget — ${esc(r.tuned.stopped_reason)}. Whatever it found came from a small sample of the space, so treat "tuned beat base on validation" as weak evidence here${fit1StrategyNote(t)}.</div>`).join("")}
  ` : `<div class="banner warn">No models were tuned — selecting none is valid. The test window is still scored so the promotion gate can apply its hard floor.</div>`;

  const sub = `${tunedRows.length} model${tunedRows.length === 1 ? "" : "s"} tuned on the validation folds · ${esc(t.method || "random")} search${t.budget && t.budget.timeout_s ? ` · ${Math.round(t.budget.timeout_s / 60)} min cap` : " · no time limit"}`;
  const space = `<div class="elig-table-wrap tw">
        <table class="elig-table fit-table">
          <thead><tr><th style="width:150px">Family</th><th>Parameters</th>
            <th style="width:175px">Method (default)</th><th style="width:85px">Trials</th></tr></thead>
          <tbody>
            ${t.search_space.map((x) => `
              <tr class="${x.tunable ? "" : "elig-disqualified"}">
                <td>${esc(x.family)}</td>
                <td class="mono-note" style="white-space:normal">${esc(x.parameters)}</td>
                <td class="mono-note" style="white-space:normal">${esc(x.method)}</td>
                <td>${esc(x.trials)}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`;
  const budget = `<div class="sub">max_trials: ${Object.entries(t.budget.max_trials).map(([k, v]) => `${k.toLowerCase()} ${v}`).join(" · ")}</div>
          <div class="sub">timeout ${t.budget.timeout_s}s · early_stop_patience ${t.budget.early_stop_patience}</div>
          <div class="sub">inner splitter: TimeSeriesSplit, never KFold</div>`;
  const untouched = `<div class="sub">lag set · window sizes · seasonal period · transform · detrending choice</div>
          <div class="sub" style="margin-top:6px">Anything that changes what data the model sees rather than how it fits. Those were decided in Prepare and Features on training data — moving them into the tuner turns a bounded search into an unbounded one.</div>`;
  const callout = `The base configuration is always trial 0, so the search can only match or beat it on the tuning folds. A tuned model losing at step 32 is therefore evidence of overfitting, not of a badly specified search.`;
  const back = `<button class="pill ghost" data-action="back-to-16">← Back</button>`;
  const fwd = `<button class="pill dark" data-action="to-gate">Test window &amp; promotion gate →</button>`;
  if (isPanel()) {
    return `
    <div class="card">
      <div class="title-row">
        <div>
          <h2 class="dv" style="margin:0">Hyperparameter tuning · ${esc(current.label)}</h2>
          <div class="mono-note">31 · ${sub}</div>
        </div>
      </div>
      <div class="callout-blue">${callout}</div>
      ${outcomes}
      <div style="margin-top:12px">${space}</div>
      <div class="foot-row">${back}${fwd}</div>
    </div>`;
  }
  const gains = tunedRows.filter((r) => r.tuned.val_mase != null && r.tuned.base_val_mase != null);
  const improved = gains.filter((r) => r.tuned.val_mase < r.tuned.base_val_mase).length;
  return `
    ${pageHead({ title: "Hyperparameter tuning", lede: callout,
      meta: `<div class="page-meta">${esc(current.label)} · ${sub}</div>`, actions: renderSeriesPicker() })}
    ${kpiStrip([
      { label: "Models tuned", value: fmtNum(tunedRows.length) },
      { label: "Improved on validation", value: `${improved} / ${gains.length || 0}`, tone: improved ? "good" : "" },
      { label: "Search", value: t.method || "random", sub: t.budget && t.budget.timeout_s ? `${Math.round(t.budget.timeout_s / 60)} min cap per model` : "no time limit" },
    ])}
    ${withSide(`${panel("Search outcomes", outcomes)}${panel("Search space", space, { flush: true })}`,
      `${panel("Budget", budget)}${panel("What tuning must not touch", untouched)}`)}
    ${pageFoot(back, fwd)}
  `;
}

// ---------------------------------------------------------------- step 32
function gateRowsFor(t) {
  const out = [];
  localRows(t.rows).forEach((r) => {
    out.push({ r, cfgName: "base", cfg: r.base });
    if (r.tuned) out.push({ r, cfgName: "tuned", cfg: r.tuned });
  });
  return out;
}

function testMetricCells(test) {
  // The reporting metrics for one configuration's test-window score.
  // MASE is what the gate decides on; these are here so a promotion can
  // be sanity-checked against bias and coverage rather than taken on
  // one number's word.
  const t = test || {};
  const n = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  return `
    <td>${n(t.mase, 2)}</td>
    <td>${n(t.mae, 1)}</td>
    <td>${n(t.rmse, 1)}</td>
    <td>${t.mape != null ? t.mape.toFixed(1) : (t.mase != null ? "suppressed" : "—")}</td>
    <td>${n(t.smape, 1)}</td>
    <td>${t.skill != null ? t.skill.toFixed(2)
      : `<span class="mono-note" title="Skill is measured against the benchmark's error on the same window; without a benchmark score there is nothing to measure against.">no benchmark</span>`}</td>
    <td>${t.bias_pct != null ? (t.bias_pct > 0 ? "+" : "") + t.bias_pct.toFixed(1) + "%" : "—"}</td>
    <td>${n(t.coverage_95, 2)}${calibratedCoverageNote(t.calibrated, "test window")}</td>`;
}

/**
 * Layer L5's line under a coverage cell: how often the calibrated P10–P90
 * band (target 80%) and its 95% band held. At step 30 the figures are
 * cross-fold -- each fold checked with offsets from the others -- and at
 * step 32 they are the held-out test window.
 */
function calibratedCoverageNote(cal, where) {
  if (!cal || (cal.coverage_80 == null && cal.coverage_95 == null)) return "";
  const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
  const off80 = cal.coverage_80 != null && Math.abs(cal.coverage_80 - 0.8) > 0.1;
  return `<br><span class="mono-note${off80 ? " bad" : ""}" title="Layer L5 · calibrated from validation errors per horizon (${esc(where)}). P10–P90 should hold about 80% of actuals, the wide band about 95%.">L5 P10–P90 ${pct(cal.coverage_80)} · 95 ${pct(cal.coverage_95)}</span>`;
}

function renderGateMetricCells(r, cfgName, cfg, leadCell = "") {
  const overridden = (state.forceEnabled || new Set()).has(`${r.model}::${r.variant}::${cfgName}`);
  return `
    <tr class="${statusClass(cfg.status)}">
      ${leadCell ? `<td>${leadCell}</td>` : ""}
      <td><b>${esc(r.model)}</b> · ${esc(r.variant)}${(cfg.test || {}).label ? `<br><span class="mono-note">${esc(cfg.test.label)}</span>` : ""}</td>
      <td>${cfgName}${overridden ? ` <span class="mono-note">(override)</span>` : ""}</td>
      <td>${cfg.val_mase != null ? cfg.val_mase.toFixed(2) : "—"}</td>
      ${testMetricCells(cfg.test)}
      <td>${cfg.delta_pct != null ? (cfg.delta_pct > 0 ? "+" : "") + cfg.delta_pct.toFixed(1) + "%" : "—"}</td>
      <td class="mono-note">${esc(cfg.status)}${cfg.gate_reason && cfg.status === "rejected" ? ` — ${esc(cfg.gate_reason)}` : ""}${cfg.not_eligible_reason ? ` — ${esc(cfg.not_eligible_reason)}` : ""}</td>
    </tr>`;
}

function statusClass(status) {
  if (status === "not eligible" || status === "rejected") return "elig-disqualified";
  if (status === "promoted" || status === "recommended") return "elig-eligible";
  return "";
}

/**
 * The series table for the Phase G tail (32-33, 34, 35).
 *
 * These three differ from the earlier screens in one way: what a row has
 * to show is a RESULT, which a series may simply not have yet. So the
 * row says which, and opening one loads whatever the server already
 * holds rather than recomputing it.
 */
function renderPhaseGTable({ body, action, status, title = "", forward = "", only = null }) {
  // `only` scopes the list to what was ticked a step earlier -- step 35
  // lists the series step 34 was told to assemble, not every series in
  // the file.
  const options = (state.seriesOptions || []).filter((o) => !only || only.has(o.key));
  const openKey = openSeriesFor(state.screen);
  const rows = options.map((o) => {
    const st = status(o);
    return {
      key: o.key,
      cells: [
        `<b>${esc(o.label)}</b>`,
        `<span class="mono-note">${o.length.toLocaleString()} rows</span>`,
        st.badge,
        `<span class="mono-note">${st.detail}</span>`,
      ],
    };
  });
  return renderSeriesTable({
    headers: [
      { label: "Series", width: "200px" },
      { label: "Rows", width: "120px" },
      { label: "State", width: "190px" },
      { label: "Detail" },
    ],
    rows,
    openKey,
    action,
    title,
    forward,
    renderPanel: (r) => (r.key === state.deSeriesKey && status(r).ready)
      ? body()
      : `<span class="spinner-line">loading ${esc(r.key)}…</span>`,
  });
}

/** Switch the Phase G screens to another series by adopting what the
 *  server already has for it. `extra` loads the result this particular
 *  screen needs on top of the fit. */
async function togglePhaseGRow(key, extra) {
  const screen = state.screen;
  if (openSeriesFor(screen) === key) {
    state.openSeries[screen] = null;
    render();
    return;
  }
  state.openSeries[screen] = key;
  render();
  try {
    if (key !== state.deSeriesKey) {
      state.deSeriesKey = key;
      state.tuneResult = null;
      state.refitResult = null;
      state.bundleManifest = null;
      await adoptStoredFit(key);
      await adoptStoredTune(key);
    }
    // Run unconditionally, not only on a switch. After a panel refit the
    // open series is already `deSeriesKey` but its result is not loaded,
    // and skipping this left the dialog on "loading…" for good.
    if (extra) await extra(key);
  } catch (err) {
    state.fatalError = err.message;
  }
  render();
}

/** The step 34 table this session already holds for one series. */
async function adoptStoredRefit(seriesKey) {
  try {
    const qs = seriesKey ? `?series=${encodeURIComponent(seriesKey)}` : "?series=";
    const data = await api(`/api/files/${state.fileId}/refit/result${qs}`);
    if (data && data.result) { state.refitResult = data.result; return true; }
    return false;
  } catch (err) {
    if (err && err.status === 404) return false;
    throw err;
  }
}

/* ------------------------------------------------- 32-33 across a panel ---
 * Two tables, for the same reason 28-30 has two: a series row is the best
 * configuration fitted on that series ALONE, and a pooled model is one
 * model serving every series with one verdict for all of them. Putting
 * them in one list made each unreadable and invited a comparison neither
 * column was making.
 *
 * The ticks here say what carries into step 34. Which CONFIGURATIONS a
 * series carries is still decided inside its own dialog; this says
 * whether that series is refit at all.
 */
async function loadPanelGate(force = false) {
  if (state.panelGate && !force) return;
  // The screen asks for this from inside its own render, so a failure has
  // to latch: the error is a banner, not a replacement screen, and without
  // the latch the next render asks again, forever.
  if (state.gateLoading || (state.gateLoadFailed && !force)) return;
  state.gateLoading = true;
  try {
    state.panelGate = await api(`/api/files/${state.fileId}/gate/panel`);
    state.gateInclude = {
      series: new Set((state.panelGate.series || [])
        .filter((r) => r.scored && r.ships).map((r) => r.series_key)),
      // A pooled model is ticked by default only when the median series
      // it covers beats that series' own benchmark -- the same floor the
      // panel gate applies. Ticking one refits it for every series it
      // covers, so defaulting them all on would quietly multiply the run.
      pooled: new Set((state.panelGate.pooled || [])
        .filter((r) => r.deployable !== false && r.test_median != null && r.test_median < 1)
        .map((r) => r.variant)),
    };
    state.gateLoadFailed = false;
  } catch (err) {
    state.fatalError = err.message;
    state.gateLoadFailed = true;
  }
  state.gateLoading = false;
  render();
}

function toggleInclude(bucket, kind, key) {
  const slot = state[bucket];
  if (!slot) return;
  const set = slot[kind];
  if (set.has(key)) set.delete(key);
  else set.add(key);
  render();
}

async function startPanelRefit() {
  if (state.busy) return;
  const inc = state.gateInclude || { series: new Set(), pooled: new Set() };
  const picks = state.downloadSelectedBySeries || {};
  const forced = state.forceEnabledBySeries || {};
  const series = Array.from(inc.series).map((key) => ({
    key,
    // Whatever the user ticked inside that series' dialog, if they opened
    // it. An empty list means "what 32-33 recommends", which the server
    // resolves -- sending the recommendation back would freeze a default
    // the server is the authority on.
    picks: Array.from(picks[key] || []),
    forced: Array.from(forced[key] || []),
  }));
  // The ticks are keyed by BOOSTER, because that is what the row is. What
  // the refit needs is the configuration key -- "Global pooled::xgboost::base"
  // or "::tuned" depending on what the gate promoted -- so the translation
  // uses the key the server itself put on the row rather than rebuilding it.
  const pooled = ((state.panelGate || {}).pooled || [])
    .filter((r) => inc.pooled.has(r.variant))
    .map((r) => ({ variant: r.variant, config: shipConfig(r) }));
  if (!series.length && !pooled.length) {
    state.fatalError = "Nothing is ticked. Tick a series or a pooled model to refit.";
    render();
    return;
  }
  state.busy = true;
  state.panelRefit = null;
  state.panelRefitProgress = null;
  state.screen = 20;
  render();
  try {
    const data = await api(`/api/files/${state.fileId}/refit/start-panel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series, pooled }),
    });
    state.panelRefitJobId = data.job_id;
    pollPanelRefit(++pollGen.refit);
  } catch (err) {
    state.fatalError = err.message;
    state.busy = false;
    render();
  }
}

async function pollPanelRefit(gen) {
  if (!state.panelRefitJobId || gen !== pollGen.refit) {
    if (endPollChain("refit", gen)) render();
    return;
  }
  let data;
  try {
    data = await api(`/api/files/${state.fileId}/refit/status?job_id=${encodeURIComponent(state.panelRefitJobId)}`);
  } catch (err) {
    pollFailed("refit", gen, err, () => pollPanelRefit(gen));
    return;
  }
  if (!data || typeof data !== "object") {
    pollFailed("refit", gen, new Error("the server sent an empty status"),
               () => pollPanelRefit(gen));
    return;
  }
  pollSucceeded("refit", gen);
  state.panelRefitProgress = data.progress;
  state.refitTiming = { elapsed: data.elapsed, stalled_for: data.stalled_for };
  if (data.status === "done") {
    state.busy = false;
    loadPanelRefit(true);
    return;
  }
  if (data.status === "error") {
    state.fatalError = data.error;
    state.busy = false;
    safeRender();
    return;
  }
  if (gen === pollGen.refit) setTimeout(() => pollPanelRefit(gen), FIT_POLL_INTERVAL_MS);
  safeRender();
}

async function loadPanelRefit(force = false) {
  if (state.panelRefit && !force) return;
  if (state.refitLoading || (state.refitLoadFailed && !force)) return;
  state.refitLoading = true;
  try {
    state.panelRefit = await api(`/api/files/${state.fileId}/refit/panel`);
    state.exportInclude = {
      series: new Set((state.panelRefit.series || [])
        .filter((r) => r.n_configs > r.n_failed).map((r) => r.series_key)),
      pooled: new Set((state.panelRefit.pooled || []).map((r) => r.variant)),
    };
    state.refitLoadFailed = false;
  } catch (err) {
    state.fatalError = err.message;
    state.refitLoadFailed = true;
  }
  state.refitLoading = false;
  render();
}

/** One row per pooled model, for 32-33 and for 34. Written out rather
 *  than run through `renderSeriesTable`, because its key is a booster and
 *  not a series and there is nothing behind an `open`. */
function renderPooledPickTable({ rows, action, include, head, cells, headers, note, empty }) {
  if (!rows.length) {
    return `<div class="mono-note" style="margin-top:10px">${esc(empty
      || "No pooled model was fitted in this run.")}</div>`;
  }
  return `
    <div class="elig-table-wrap" style="margin-top:10px">
      <table class="elig-table fit-table">
        <thead><tr>
          <th style="width:56px">${esc(head)}</th>
          ${headers.map((h) => `<th${h.width ? ` style="width:${h.width}"` : ""}>${esc(h.label)}</th>`).join("")}
        </tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr class="${r.deployable === false || !include.has(r.variant) ? "status-not-eligible" : ""}">
              <td>${r.deployable === false
                ? `<span class="mono-note" title="${esc(r.blocked_reason || "")}">⊘</span>`
                : `<input type="checkbox" class="elig-checkbox" ${include.has(r.variant) ? "checked" : ""}
                    data-action="${action}" data-key="${esc(r.variant)}"
                    aria-label="Include the pooled ${esc(r.label)} model">`}</td>
              ${cells(r).map((c, i) => `<td${headers[i] && headers[i].wrap ? ' style="white-space:normal"' : ""}>${c}</td>`).join("")}
            </tr>`).join("")}
        </tbody>
      </table>
    </div>
    ${note ? `<div class="mono-note" style="margin-top:6px">${note}</div>` : ""}`;
}

/** Which configuration a pooled model will be refit as: the user's pick
 *  if they made one, otherwise what the gate decided. */
function shipConfig(row) {
  const chosen = (state.pooledShip || {})[row.variant];
  if (chosen === "tuned" && !row.has_tuned) return "base";
  return chosen || row.config;
}

function renderPanelGateScreen() {
  const g = state.panelGate;
  if (!g) {
    loadPanelGate();
    return `<div class="card">${phaseBreadcrumb("G")}<span class="spinner-line">reading what 31–33 decided…</span></div>`;
  }
  const inc = state.gateInclude || { series: new Set(), pooled: new Set() };
  const num = (v, dp) => (v != null ? v.toFixed(dp) : "—");
  const picksFor = (key) => (state.downloadSelectedBySeries || {})[key];

  const seriesRows = (g.series || []).map((r) => {
    const own = picksFor(r.series_key);
    const n = own ? own.size : (r.pre_ticked || []).length;
    return {
      key: r.series_key,
      checked: inc.series.has(r.series_key),
      tickable: r.scored && !!r.ships,
      openable: r.scored,
      // The reason is already in the "Ships after the gate" cell; the
      // control column would print it a second time.
      note: "",
      cells: [
        `<b>${esc(r.label)}</b>`,
        `<span class="mono-note">${(r.rows || 0).toLocaleString()} rows</span>`,
        r.ships
          ? `${esc(r.ships.model)} <span class="mono-note">· ${esc(r.ships.variant)}</span>
             <span class="pill small">${esc(r.ships.config)}</span>`
          : `<span class="mono-note">${esc(r.note || "nothing cleared the gate")}</span>`,
        r.ships ? num(r.ships.test_mase, 2) : "—",
        `<span class="mono-note">${n} of ${r.n_offered} offered</span>`,
      ],
    };
  });

  const nSeries = inc.series.size;
  const nPooled = inc.pooled.size;
  // Both counts, because they are two independent decisions: a series is
  // ticked for its own models, a pooled model for the whole pool it was
  // fitted on. The button said only the first, so ticking a pooled model
  // changed nothing it could see.
  const parts = [];
  if (nSeries) parts.push(`${nSeries} series`);
  if (nPooled) parts.push(`${nPooled} pooled model${nPooled === 1 ? "" : "s"}`);
  const forward = `<button class="pill dark" data-action="panel-refit-start"
      ${parts.length ? "" : "disabled"}>${parts.length
        ? `Refit ${parts.join(" and ")} on full history →`
        : "Tick a series or a pooled model first →"}</button>`;

  return `
    ${pageHead({ title: "Test window & select models",
      lede: "Every number here was scored on the held-out window once, after the search finished. Tick what carries into the refit; a series' own configurations are chosen inside its dialog.",
      meta: `<div class="page-meta">scored once, simultaneously · ${g.n_scored} of ${(g.series || []).length} series scored</div>` })}
    ${kpiStrip([
      { label: "Series scored", value: `${g.n_scored} / ${(g.series || []).length}` },
      { label: "Series to refit", value: fmtNum(nSeries), tone: nSeries ? "good" : "" },
      { label: "Pooled models to refit", value: fmtNum(nPooled) },
    ])}
    <div class="panel">
      <div class="panel-head"><h2 class="panel-title">Series results · ${(g.series || []).length}</h2>
        <div class="panel-extra">best configuration on each series alone, scored on its own test window</div></div>
      ${renderSeriesTable({
        headers: [
          { label: "Series", width: "200px" },
          { label: "Rows", width: "110px" },
          { label: "Ships after the gate", width: "290px", wrap: true },
          { label: "TEST MASE", width: "120px" },
          { label: "Kept", wrap: true },
        ],
        rows: seriesRows,
        openKey: openSeriesFor(state.screen),
        action: "gate-open",
        title: "32–33 · Gate & what to keep",
        checkbox: { head: "REFIT", action: "gate-include-series",
                    label: (r) => `Refit ${r.key || "this series"} on full history` },
        renderPanel: (r) => (r.key === state.deSeriesKey && state.tuneResult)
          ? gateSeriesBody()
          : `<span class="spinner-line">loading ${esc(seriesLabelFor(r.key))}…</span>`,
        footNote: "<b>Kept</b> counts the configurations ticked inside that series' dialog. "
          + "Leaving it at the recommendation is the common path — the server resolves it at refit time.",
      })}

    </div>
    <div class="panel">
      <div class="panel-head"><h2 class="panel-title">Pooled model results · ${(g.pooled || []).length}</h2>
        <div class="panel-extra">one model across the panel — ticking it refits it for every series it covers</div></div>
      ${renderPooledPickTable({
        rows: g.pooled || [],
        action: "gate-include-pooled",
        include: inc.pooled,
        head: "REFIT",
        headers: [
          { label: "Pooled model", width: "210px" },
          { label: "Ships", width: "140px" },
          { label: "TEST median", width: "140px" },
          { label: "TEST SKILL median", width: "150px" },
          { label: "Covers", width: "130px" },
          { label: "Gate", wrap: true },
        ],
        cells: (r) => [
          `<b>Pooled · ${esc(r.label)}</b>`,
          // The gate picks one of the two; which one to deploy is the
          // user's call. A search that lost by less than the margin is
          // still a configuration they may have reasons to prefer, and
          // the floor still applies to whichever they choose.
          r.has_tuned
            ? ["base", "tuned"].map((cfgName) => `<span class="pill small ${
                shipConfig(r) === cfgName ? "dark" : ""}" data-action="pooled-ship"
                data-key="${esc(r.variant)}" data-value="${cfgName}">${cfgName}</span>`).join(" ")
            : `<span class="pill small">${esc(r.config)}</span>`,
          num(shipConfig(r) === "tuned" && r.median_tuned != null
              ? r.median_tuned : (r.median_base != null ? r.median_base : r.test_median), 2),
          num(shipConfig(r) === "tuned" && r.skill_tuned != null
              ? r.skill_tuned : (r.skill_base != null ? r.skill_base : r.test_skill), 2),
          // Covered is not the same as deployable: the per-series floor
          // still applies, so a series this model loses to its own
          // benchmark on gets no pooled bundle however good the median is.
          `<span class="mono-note">${r.n_covered} series${
            r.n_deployable_series != null && r.n_deployable_series < r.n_covered
              ? `<br>${r.n_deployable_series} clear their own floor` : ""}</span>`,
          r.deployable === false
            ? `<span class="mono-note">not eligible — ${esc(r.blocked_reason || "loses to the benchmark on held-out data")}</span>`
            : `<span class="mono-note">${esc(r.gate_note || (r.promoted ? "promoted" : "base kept"))}</span>`,
        ],
        empty: "No pooled model was fitted in this run — tick a booster in the pooled table at 28–30.",
        note: "TEST median is the median of the covered series' scaled MASE, where the benchmark is 1.00 — "
          + "below 1.00 means the median series is better off with this one pooled model than with its own benchmark.",
      })}
    </div>
    ${pageFoot(`<button class="pill ghost" data-action="back-to-17">← Back to tuning</button>`, forward)}
  `;
}

/** Steps 32-33 for ONE series: the gate's verdict on every
 *  configuration, and the checkbox that carries one into step 34.
 *  Lifted out of `renderScreen18` so the panel screen can show it
 *  behind `open` -- the same move `tuneSeriesBody` made, and for the
 *  same reason: a screen-local closure cannot be a dialog's body. */
function gateSeriesBody() {
  const t = state.tuneResult;
  if (!t) return `<span class="spinner-line">loading this series’ gate…</span>`;
  const valFoldNote = valFoldLabel(t);
  const bench = t.benchmark_test;
  return `
      ${t.no_test_window ? `<div class="banner warn">There was no separate test window — step 12 fell back to rolling-origin CV for this series. The headline figures below are not fully held out, and the gate's hard floor can't be applied.</div>` : ""}
      ${t.no_model_helped ? `<div class="banner error"><span class="banner-title">no model helped</span><br>Every candidate lost to ${esc(bench ? "Seasonal Naive" : "the benchmark")} on held-out data, so none of them is offered. That is a legitimate, reportable result, not a failed run — and the benchmark itself is offered for download on the next screen, because it is what to use.</div>` : ""}

      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table fit-table">
          <thead><tr>
            <th title="Carry this configuration into step 34. A configuration the gate rejected has no checkbox until you enable it.">KEEP</th>
            <th>MODEL</th><th>CONFIG</th><th title="Scored on the inner folds the tuner used, which are the most recent ones, not on every fold like step 30 MASE. A model that fails only in an early fold looks better here than it did there.">VAL MASE<br><span class="th-sub">${valFoldNote}</span></th><th>TEST<br>MASE</th><th>TEST<br>MAE</th><th>TEST<br>RMSE</th>
            <th>TEST<br>MAPE%</th><th>TEST<br>sMAPE%</th><th>TEST<br>SKILL</th><th>TEST<br>BIAS%</th><th>TEST<br>COV95</th>
            <th>Δ vs BASE</th><th>GATE · tuned &lt; base × ${t.promotion_margin}</th>
          </tr></thead>
          <tbody>
            ${gateRowsFor(t).map(({ r, cfgName, cfg }) =>
              renderGateMetricCells(r, cfgName, cfg, keepCell(r, cfgName, cfg))).join("")}
            ${bench ? `
              <tr>
                <td>${t.no_model_helped
                  ? `<input type="checkbox" class="elig-checkbox" data-action="download-toggle" data-key="Seasonal Naive::benchmark::base" ${(state.downloadSelected || new Set()).has("Seasonal Naive::benchmark::base") ? "checked" : ""}>`
                  : `<span class="mono-note">—</span>`}</td>
                <td><b>Seasonal Naive</b> · benchmark</td><td>benchmark</td><td>—</td>
                ${testMetricCells(bench)}
                <td>—</td>
                <td class="mono-note">${t.no_model_helped
                  ? "offered because no model beat it — this is the fallback, not a winner"
                  : "the floor every row above must clear"}</td>
              </tr>` : ""}
          </tbody>
        </table>
      </div>

      <div class="step-grid" style="margin-top:12px">
        <div class="step-card">
          <div class="step-num">SCORED ONCE, SIMULTANEOUSLY</div>
          <div class="mono-note">Scoring several models here does not burn the window, provided they are scored once with no iteration afterwards. What burns it is going back to tune again after seeing these numbers.</div>
          ${bench ? `<div class="mono-note">Step 12 sizes the test window at exactly the horizon, so this verdict rests on ${bench.n_test_periods} held-out period${bench.n_test_periods === 1 ? "" : "s"}. VAL averages the ${esc(valFoldNote)} the tuner scored on and TEST does not, so the two columns can differ by more than model quality alone — that thinness is the price of never touching this window until now.${t.val_folds && t.total_folds && t.val_folds < t.total_folds ? ` Step 30 MASE covers all ${t.total_folds}, so a model that fails only in an early fold reads better here than it did there — compare the two before trusting either.` : ``}</div>` : ""}
        </div>
        <div class="step-card">
          <div class="step-num">WHY A MARGIN AT ALL</div>
          <div class="mono-note">The ${((1 - t.promotion_margin) * 100).toFixed(0)}% margin covers what the metric does not show: more parameters fitted to a finite sample, more brittleness under drift, a wider gap between validation and production. Tuning that buys 1% is not worth those.</div>
          <div class="mono-note">Widened to ${((1 - t.wide_spread_margin) * 100).toFixed(0)}% when the trial spread was wide — that search probably got lucky, and luck does not transfer.</div>
        </div>
      </div>

      <div class="pill-row" style="margin-top:10px">
        <span class="subtle">${(state.downloadSelected || new Set()).size} configuration${(state.downloadSelected || new Set()).size === 1 ? "" : "s"} kept${isPanel() ? " for this series" : ""}. A rejected one is shown disabled with its reason, never hidden — someone who sees <i>why</i> only the base model is offered trusts the pipeline more than someone who finds a model silently missing.</span>
      </div>
  `;
}

function renderScreen18() {
  // A panel owns this screen outright: two tables, series and pooled,
  // each ticked for what carries into step 34. The single-series
  // branch below is the original screen.
  if (isPanel()) return renderPanelGateScreen();
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  const t = state.tuneResult;
  if (!t) return `<div class="card">${phaseBreadcrumb("G")}<span class="spinner-line">no gate result yet…</span></div>`;
  const bench = t.benchmark_test;
  // Disabled until something is kept, and it says so rather than going
  // quiet -- the same control in the dialog as in the footer, so the
  // reason you cannot go on is wherever you happen to be looking.
  const kept = (state.downloadSelected || new Set()).size;
  const forward = `<button class="pill dark" data-action="to-refit" ${kept ? "" : "disabled"}>${kept ? "Refit on full history →" : "Keep a configuration first →"}</button>`;

  return `
    ${pageHead({ title: "Test window & the promotion gate",
      lede: "Every carried configuration meets the held-out test window once, at the same time. Tick what goes on to the refit.",
      meta: `<div class="page-meta">${esc(current.label)} · scored once, simultaneously${bench ? ` · ${bench.n_test_periods} held-out periods` : ""}</div>`,
      actions: renderSeriesPicker() })}
    ${kpiStrip([
      bench && bench.mase != null ? { label: "Benchmark on test", value: bench.mase.toFixed(2), sub: "seasonal naive" } : null,
      { label: "Configurations kept", value: fmtNum(kept), tone: kept ? "good" : "warn", sub: kept ? "go on to the refit" : "keep at least one" },
    ])}
    ${panel("", gateSeriesBody())}
    ${renderEnsembleTuningCard(t)}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-17">← Back</button>`, forward)}
  `;
}

/**
 * The KEEP control, lifted out of what used to be a separate step 33.
 *
 * 32 and 33 were the same table twice: the gate's verdict, then the same
 * rows again with fewer metrics and a checkbox. They are one screen now,
 * so the verdict and the decision it drives sit in the same row.
 *
 * A gate-rejected configuration has no checkbox until it is explicitly
 * enabled, and the override is recorded against the run.
 */
/** Layer L2 after step 31: what each member uses (decided on validation),
 *  and the weights and score before and after. */
function renderEnsembleTuningCard(t) {
  const row = ((t && t.rows) || []).find((r) => r.model === "Ensemble");
  const et = row && row.ensemble_tuning;
  if (!et) return "";
  const n = (v) => (v == null ? "—" : Number(v).toFixed(2));
  const pct = (v) => `${Math.round((v || 0) * 100)}%`;
  const short = (k) => k.replace("::", " · ");
  const keys = Object.keys(et.weights_after || et.weights_before || {});
  return `
    <div class="card" style="margin-top:14px">
      <h3 style="margin:0">Ensemble after tuning its members <span class="mono-note">(layer L2)</span></h3>
      <div class="mono-note">Base or tuned was decided on <b>validation</b> for each member; the test window above is the ensemble's first look.</div>
      <div class="elig-table-wrap" style="margin-top:10px"><table class="elig-table">
        <thead><tr><th>Member</th><th>Base · validation</th><th>Tuned · validation</th><th>Used</th><th>Why</th></tr></thead>
        <tbody>${et.members.map((m) => `<tr><td><b>${esc(short(m.key))}</b></td><td>${n(m.base_val)}</td>
          <td>${n(m.tuned_val)}</td>
          <td><span class="pill small${m.used === "tuned" ? " dark" : ""}">${esc(m.used)}</span></td>
          <td class="mono-note">${esc(m.reason || "")}</td></tr>`).join("")}</tbody>
      </table></div>
      <div class="elig-table-wrap" style="margin-top:10px"><table class="elig-table">
        <thead><tr><th></th>${keys.map((k) => `<th>${esc(short(k))}</th>`).join("")}<th>Method</th><th>Ensemble · honest validation</th></tr></thead>
        <tbody>
          <tr><td><b>Before tuning</b></td>${keys.map((k) => `<td>${pct((et.weights_before || {})[k])}</td>`).join("")}
            <td>${esc(et.method_before || "—")}</td><td>${n(et.val_before)}</td></tr>
          <tr><td><b>After tuning</b></td>${keys.map((k) => `<td>${pct((et.weights_after || {})[k])}</td>`).join("")}
            <td>${esc(et.method_after || "—")}</td><td><b>${n(et.val_after)}</b></td></tr>
        </tbody>
      </table></div>
      ${et.changed ? "" : `<div class="banner" style="margin-top:8px">No member was kept tuned, so the ensemble is unchanged from step 30.</div>`}
      ${et.changed && et.beats_best_member === false ? `<div class="banner warn" style="margin-top:8px">After tuning, the blend does not beat its best member (${esc(short(et.best_member || ""))} ${n(et.best_member_val)}) on validation.</div>` : ""}
    </div>`;
}

function keepCell(r, cfgName, cfg) {
  const key = `${r.model}::${r.variant}::${cfgName}`;
  const picked = state.downloadSelected || new Set();
  const forced = state.forceEnabled || new Set();
  if (cfg.status === "not eligible") {
    return `<span class="mono-note" title="${esc(cfg.not_eligible_reason || "not eligible")}">⊘</span>`;
  }
  if (cfg.status === "rejected" && !forced.has(key)) {
    return `<span class="pill small" data-action="force-enable" data-key="${esc(key)}" title="${esc(cfg.gate_reason || "rejected")}">⊘ enable</span>`;
  }
  return `<input type="checkbox" class="elig-checkbox" data-action="download-toggle" data-key="${esc(key)}" ${picked.has(key) ? "checked" : ""}>`;
}

// ---------------------------------------------------------------- step 33
/**
 * Saves made from THIS run, for this bundle.
 *
 * The bundle key is "<model>::<variant>::<config>" -- the same string in
 * every run that fits the same family. Matching on it alone put "saved
 * as weekly sales v2" under a bundle built from a different file, in a
 * run where nothing had been saved yet: the row claimed a save that did
 * not exist for it. The file id is what ties a save to the run that made
 * it, and a model saved before that id was recorded simply does not
 * match, which is the right answer rather than a guess.
 */
/** A saved model's version, as a small tag. Versions count per project. */
function versionTag(m) {
  return m && m.version ? ` <span class="pill small ver-tag">v${esc(String(m.version))}</span>` : "";
}

/** The version the next save from this run will get: one past the highest
 *  already saved in the run's project (or in the run, outside a project). */
function nextSaveVersion() {
  const scope = (state.bundleManifest && state.bundleManifest.version_scope)
    || (state.projectId ? state.projectId : state.fileId ? `file:${state.fileId}` : null);
  if (!scope) return null;
  const used = (state.savedModels || []).filter((m) => m.version_scope === scope).map((m) => m.version || 0);
  return 1 + Math.max(0, ...used);
}

function nextVersionNote() {
  const v = nextSaveVersion();
  return v ? `<span class="mono-note ver-next" title="versions count per project">saves as <b>v${v}</b></span>` : "";
}

function savedFromThisRun(key, seriesKey) {
  // `seriesKey` matters on a panel: a bundle key is "<model>::<variant>::
  // <config>" with no series in it, so every series that refit the same
  // configuration has the SAME key. Matching on the key alone marked one
  // series' bundle "saved as <the name another series was saved under>".
  // Pass the series to scope it; omit it only where there is no series.
  return (state.savedModels || []).filter((m) =>
    m.key === key && m.file_id && m.file_id === state.fileId
    && (seriesKey === undefined || (m.series_key || "") === (seriesKey || "")));
}


// ---------------------------------------------------------------- step 34
/* ---------------------------------------------------- 34 across a panel ---
 * The same two tables as 32-33, one step later: what was actually refit,
 * and what step 35 should assemble out of it.
 */
function renderPanelRefitScreen() {
  if (!state.panelRefit) {
    if (state.busy || state.panelRefitJobId) {
      const p = state.panelRefitProgress;
      return `
        <div class="card">
          ${phaseBreadcrumb("G")}
          <h2 class="dv" style="margin:0">34 · Refit on full history</h2>
          <div class="mono-note">34 · retraining every ticked configuration on train + validation + test</div>
          <div class="spinner-line" style="margin-top:12px">${p ? esc(p.message || "") : "starting…"}${p && p.total ? ` — ${p.current}/${p.total}` : ""}</div>
          ${stepElapsedNote(state.refitTiming)}
          <div class="mono-note" style="margin-top:8px">Each configuration is retrained with its exact hyperparameters — never re-searched. A pooled model is retrained once per series it covers, because its forecast for a series is what that series' bundle carries.</div>
        </div>`;
    }
    loadPanelRefit();
    return `<div class="card">${phaseBreadcrumb("G")}<span class="spinner-line">reading what step 34 produced…</span></div>`;
  }
  const r = state.panelRefit;
  if (!(r.series || []).length) {
    return `
      <div class="card">
        ${phaseBreadcrumb("G")}
        <h2 class="dv" style="margin:0">34 · Refit on full history</h2>
        <div class="banner warn" style="margin-top:10px">Nothing has been refit yet. Tick what to carry forward at 32–33 and run it.</div>
        <div class="foot-row"><button class="pill ghost" data-action="back-to-19">← Back to 32–33</button></div>
      </div>`;
  }
  const inc = state.exportInclude || { series: new Set(), pooled: new Set() };
  const rows = r.series.map((x) => ({
    key: x.series_key,
    checked: inc.series.has(x.series_key),
    tickable: x.n_configs > 0,
    openable: true,
    cells: [
      `<b>${esc(x.label)}</b>`,
      `<span class="mono-note">${(x.n_rows || 0).toLocaleString()} rows</span>`,
      `${x.n_configs}${x.n_failed ? ` <span class="mono-note">· ${x.n_failed} failed</span>` : ""}`,
      `<span class="mono-note">${esc(x.history_end || "—")}</span>`,
      `<span class="mono-note">${(x.configs || []).map((c) => esc(`${c.model} · ${c.config}`)).join(", ") || "—"}</span>`,
    ],
  }));
  const nPicked = inc.series.size + inc.pooled.size;
  const forward = `<a class="pill dark" data-action="to-export" style="cursor:pointer"
      ${nPicked ? "" : 'aria-disabled="true"'}>To bundles →</a>`;

  return `
    <div class="card">
      ${phaseBreadcrumb("G")}
      <div class="title-row">
        <div>
          <h2 class="dv" style="margin:0">34 · Refit on full history</h2>
          <div class="mono-note">34 · ${r.series.length} series refit on all of their history</div>
        </div>
      </div>
      <div class="callout-blue">These models were trained on the test window too. Holding it out bought an honest score, and that score has already been taken — discarding the data now would be pure loss. <b>The model you deploy is therefore never itself scored, and never can be.</b> Tick what step 35 should assemble into a bundle.</div>
      ${(r.failed || []).length ? `<div class="banner warn" style="margin-top:10px">
        ${r.failed.length} series could not be refit and ${r.failed.length === 1 ? "is" : "are"} not
        in the tables below: ${r.failed.map((f) => `<b>${esc(f.label)}</b> — ${esc(f.error)}`).join("; ")}.
        A pooled model is refit once per series it covers, so a series that cannot be refit has no
        pooled bundle either.</div>` : ""}

      <h3 class="dv" style="margin:14px 0 0">Series results · ${r.series.length}</h3>
      <div class="mono-note">What each series carried forward on its own. <b>open</b> shows the forecast each configuration produced.</div>
      ${renderSeriesTable({
        headers: [
          { label: "Series", width: "200px" },
          { label: "Rows", width: "110px" },
          { label: "Configurations", width: "140px" },
          { label: "History through", width: "150px" },
          { label: "Refit", wrap: true },

        ],
        rows,
        openKey: openSeriesFor(state.screen),
        action: "refit-open",
        title: "34 · Refit on full history",
        checkbox: { head: "EXPORT", action: "export-include-series",
                    label: (x) => `Assemble a bundle for ${x.key || "this series"}` },
        renderPanel: (x) => (x.key === state.deSeriesKey && state.refitResult)
          ? refitSeriesBody()
          : `<span class="spinner-line">loading ${esc(seriesLabelFor(x.key))}…</span>`,
      })}

      <h3 class="dv" style="margin:18px 0 0">Pooled model results · ${(r.pooled || []).length}</h3>
      <div class="mono-note">One model per booster, retrained across the panel. It appears once here however many series it forecasts.</div>
      ${renderPooledPickTable({
        rows: r.pooled || [],
        action: "export-include-pooled",
        include: inc.pooled,
        head: "EXPORT",
        headers: [
          { label: "Pooled model", width: "210px" },
          { label: "Config", width: "110px" },
          { label: "Series refit", width: "140px" },
          { label: "Failed", width: "110px" },
          { label: "For", wrap: true },
        ],
        cells: (x) => [
          `<b>Pooled · ${esc(x.label)}</b>`,
          `<span class="pill small">${esc(x.config || "base")}</span>`,
          `${(x.series || []).length}`,
          x.n_failed ? `<span class="mono-note">${x.n_failed}</span>` : `<span class="mono-note">—</span>`,
          `<span class="mono-note">${(x.series || []).map((e) => esc(e.label)).join(", ")}</span>`,
        ],
        empty: "No pooled model was carried into step 34 — either none was fitted, or the one that "
          + "was is not deployable and 32–33 said so.",
        note: "A pooled bundle is assembled per series, because the forecast it ships is that series' forecast. "
          + "Unticking it here leaves the model out of every bundle.",
      })}

      <div class="foot-row">
        <div style="display:flex;gap:10px;align-items:center">
          <button class="pill ghost" data-action="back-to-19">← Back to 32–33</button>
        </div>
        ${forward}
      </div>
    </div>
  `;
}

/** Step 34 for ONE series, as the dialog body. Same lift as
 *  `gateSeriesBody`: a screen-local closure cannot be a dialog's. */
function refitSeriesBody() {
  const r = state.refitResult;
  if (!r) return `<span class="spinner-line">loading this series’ refit…</span>`;
  const expanded = state.refitExpanded || new Set();
  const failed = (r.results || []).filter((x) => x.error);
  return `
      <div class="callout-blue">These models were trained on the test window too. Holding it out bought an honest score, and that score has already been taken — discarding the data now would be pure loss. <b>The model you deploy is therefore never itself scored, and never can be:</b> there is nothing left to score it on. The figure beside each row belongs to the same configuration trained the same way on slightly less data.</div>

      ${failed.length ? `<div class="banner warn" style="margin-top:10px">${failed.length} configuration${failed.length === 1 ? "" : "s"} failed to refit and ${failed.length === 1 ? "is" : "are"} shown below with the reason. The rest are unaffected.</div>` : ""}

      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table fit-table">
          <thead><tr>
            <th></th><th>MODEL</th><th>CONFIG</th><th>FITTED AS</th><th>ROWS</th>
            <th>ORIGIN</th><th>NEXT ${r.horizon} PERIOD${r.horizon === 1 ? "" : "S"}</th><th>TEST MASE<br>(of its twin)</th><th>STATUS</th>
          </tr></thead>
          <tbody>
            ${r.results.map((x) => {
              const open = expanded.has(x.key);
              const first = (x.forecast || [])[0];
              const testMase = (x.test_metrics || {}).mase;
              return `
                <tr class="${x.error ? "status-not-eligible" : ""}">
                  <td>${x.error ? "⊘" : `<span class="pill small" data-action="refit-expand" data-key="${esc(x.key)}">${open ? "hide" : "open"}</span>`}</td>
                  <td><b>${esc(x.model)}</b> · ${esc(x.variant)}</td>
                  <td>${esc(x.config)}${x.forced_override ? ` <span class="mono-note">(override)</span>` : ""}</td>
                  <td class="mono-note">${esc(x.label || (x.info || {}).strategy || "—")}</td>
                  <td>${x.n_rows}</td>
                  <td>${esc(x.origin_date || "—")}</td>
                  <td>${first ? `${first.mean != null ? first.mean.toFixed(2) : "—"} <span class="mono-note">from ${esc(first.date)}</span>` : "—"}</td>
                  <td>${testMase != null ? testMase.toFixed(2) : "—"}</td>
                  <td class="mono-note">${x.error ? esc(x.error) : (x.recommended ? "recommended" : "selected")}</td>
                </tr>
                ${open && !x.error ? `
                  <tr><td colspan="9">
                    <div class="elig-table-wrap">
                      <table class="elig-table">
                        <thead><tr><th>DATE</th><th>FORECAST</th><th>LOWER 95%</th><th>UPPER 95%</th></tr></thead>
                        <tbody>
                          ${(x.forecast || []).map((f) => `
                            <tr><td>${esc(f.date)}</td>
                              <td>${f.mean != null ? f.mean.toFixed(3) : "—"}</td>
                              <td>${f.lower != null ? f.lower.toFixed(3) : "—"}</td>
                              <td>${f.upper != null ? f.upper.toFixed(3) : "—"}</td></tr>`).join("")}
                        </tbody>
                      </table>
                    </div>
                    ${Object.keys(x.params || {}).length ? `<div class="mono-note" style="margin-top:6px">hyperparameters, verbatim from step 32: <code>${esc(JSON.stringify(x.params))}</code></div>` : `<div class="mono-note" style="margin-top:6px">base configuration — no tuned hyperparameters</div>`}
                  </td></tr>` : ""}`;
            }).join("")}
          </tbody>
        </table>
      </div>

      <div class="step-grid" style="margin-top:12px">
        <div class="step-card">
          <div class="step-num">A NEW TRANSFORMER, NOT A REUSED ONE</div>
          <div class="mono-note">The imputer, the frozen medians, the scaler, the detrending line and the step 17 transform were all refitted here as new objects on full history. A fold's transformer is fitted on a prefix of what this model trained on — deploying one would mean shipping a transform the model never saw.</div>
        </div>
        <div class="step-card">
          <div class="step-num">WHY EVERY CHECKED ROW, NOT JUST THE WINNER</div>
          <div class="mono-note">Refitting later is not equivalent. The fold transformers are gone by then, and re-searching hyperparameters can land somewhere other than what was validated.</div>
        </div>
      </div>
  `;
}

function renderScreen20() {
  // A panel owns this screen: two tables, series and pooled, each
  // ticked for what step 35 assembles.
  if (isPanel()) return renderPanelRefitScreen();
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  const r = state.refitResult;
  if (!r) {
    const p = state.refitProgress;
    return `
      ${pageHead({ title: "Refit on full history", lede: "Retraining every kept configuration on train + validation + test.",
        meta: `<div class="page-meta">${esc(current.label)}</div>` })}
      <div class="panel">
        <div class="spinner-line">${p ? esc(p.message || "") : "starting…"}${p && p.total ? ` — ${p.current}/${p.total}` : ""}</div>
        ${stepElapsedNote(state.refitTiming)}
        <div class="mono-note" style="margin-top:8px">Each configuration is retrained with its exact hyperparameters — never re-searched. Re-running the search on more data can land on different orders than were validated, and then the number you saw no longer describes the model you get.</div>
      </div>`;
  }
  if (r.no_picks) {
    return `
      ${pageHead({ title: "Refit on full history" })}
      <div class="banner warn">${esc(r.note || "Nothing selectable was checked at step 33.")}</div>
      ${pageFoot(`<button class="pill ghost" data-action="back-to-19">← Back to selection</button>`)}`;
  }

  const expanded = state.refitExpanded || new Set();
  // The refit detail is what `open` shows for a series. It used to sit
  // under the table, with the row saying "refit below" -- which read
  // fine while a row expanded in place, but `open` is a dialog now, so
  // a dialog over an empty table is all the reader would have got.

  const failed = r.results.filter((x) => x.error);

  return `
    ${pageHead({ title: "Refit on full history",
      lede: "The kept configurations are retrained on every period, with their exact settings — never re-searched — so the model you deploy is the one that was validated.",
      meta: `<div class="page-meta">${esc(current.label)} · ${r.results.length} configuration${r.results.length === 1 ? "" : "s"} retrained on all ${r.n_rows} periods, through ${esc(r.history_end)}</div>` })}
    ${kpiStrip([
      { label: "Configurations refit", value: fmtNum(r.results.length - failed.length), tone: failed.length ? "warn" : "good", sub: failed.length ? `${failed.length} failed` : "all succeeded" },
      { label: "Periods used", value: fmtNum(r.n_rows), sub: `through ${esc(r.history_end)}` },
    ])}
    ${panel("", refitSeriesBody())}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-19">← Back to the gate</button>
        <button class="pill ghost" data-action="to-refit" ${state.busy ? "disabled" : ""}>${state.busy ? "…" : "Refit again"}</button>`,
      `<button class="pill dark" data-action="to-export">To bundles →</button>`)}
  `;
}

// ---------------------------------------------------------------- step 35
/**
 * Step 35's pooled table: one row per pooled model ticked at 34, and its
 * zip for every series it was refit on.
 *
 * A pooled bundle is assembled per series because the forecast it ships
 * is that series' forecast, and a bundle with no forecast is not
 * deployable. So the model is one row and the zips sit behind it, rather
 * than one zip carrying six forecasts with no way to say which is which.
 */
async function togglePooledBundles(variant) {
  if (state.pooledBundlesOpen === variant) {
    state.pooledBundlesOpen = null;
    render();
    return;
  }
  state.pooledBundlesOpen = variant;
  render();
  if (state.pooledBundles[variant]) return;
  try {
    state.pooledBundles[variant] = await api(
      `/api/files/${state.fileId}/bundles/pooled?variant=${encodeURIComponent(variant)}`);
  } catch (err) {
    state.fatalError = err.message;
    state.pooledBundlesOpen = null;
  }
  render();
}

function renderPooledBundlesTable() {
  const inc = (state.exportInclude || {}).pooled;
  const refit = ((state.panelRefit || {}).pooled) || [];
  const rows = refit.filter((r) => !inc || inc.has(r.variant));
  const head = `<h3 class="dv" style="margin:18px 0 0">Pooled model bundles · ${rows.length}</h3>`;
  if (!rows.length) {
    return `${head}
      <div class="mono-note" style="margin-top:4px">No pooled model was ticked for export at step 34.</div>`;
  }
  const open = state.pooledBundlesOpen;
  const loaded = state.pooledBundles || {};
  const body = rows.map((r) => {
    const detail = loaded[r.variant];
    const isOpen = open === r.variant;
    const ok = detail ? (detail.series || []).filter((x) => !x.error).length : null;
    return `
      <tbody class="${isOpen ? "series-open" : ""}">
        <tr>
          <td><b>Pooled · ${esc(r.label)}</b></td>
          <td><span class="pill small">${esc(r.config || "base")}</span></td>
          <td><span class="mono-note">${(r.series || []).length} series</span></td>
          <td><span class="mono-note">${detail
            ? `${ok} zip${ok === 1 ? "" : "s"} assembled`
            : "open to assemble"}</span></td>
          <td style="text-align:right">
            <a class="pill small dark" style="margin-right:6px"
               href="/api/files/${state.fileId}/bundles/pooled/download?variant=${encodeURIComponent(r.variant)}"
               download>download all ${(r.series || []).length}</a>
            <span class="pill small" data-action="pooled-bundles-open"
              data-key="${esc(r.variant)}">${isOpen ? "hide" : "open"}</span></td>
        </tr>
        ${isOpen ? `<tr class="sub-row"><td colspan="5">
          <div class="sub-panel">${detail
            ? renderPooledBundleList(detail)
            : `<span class="spinner-line">assembling this model's zips…</span>`}</div></td></tr>` : ""}
      </tbody>`;
  }).join("");
  return `${head}
    <div class="mono-note" style="margin-top:4px">One model across the pool, and one zip per series it
      forecasts: each carries the same estimator with that series' own history, preprocessing and
      forward forecast. <b>download all</b> is the set in a single file;
      <code>open</code> lists them one by one and is where a series is saved under a name.
      They cannot be one runnable bundle — <code>inference.py</code> forecasts one series, against
      one schema, and a saved model is something Predict runs.</div>
    <div class="elig-table-wrap" style="margin-top:10px">
      <table class="elig-table series-table">
        <thead><tr>
          <th style="width:220px">Pooled model</th><th style="width:110px">Config</th>
          <th style="width:140px">Refit for</th><th>Bundles</th><th style="width:110px"></th>
        </tr></thead>
        ${body}
      </table>
    </div>`;
}

function renderPooledBundleList(detail) {
  return `
    <table class="elig-table sub-table">
      <thead><tr><th style="width:200px">Series</th><th style="width:110px">Size</th>
        <th>File</th><th style="width:110px">Get</th>
        <th style="width:260px">Save under a name</th></tr></thead>
      <tbody>
        ${(detail.series || []).map((x) => {
          const saveKey = `${x.series_key}|${x.key}`;
          return `
          <tr class="${x.error ? "status-not-eligible" : ""}">
            <td><b>${esc(x.label)}</b></td>
            <td>${x.error ? "—" : humanBytes(x.bytes)}</td>
            <td class="mono-note">${esc(x.filename || x.error || "—")}</td>
            <td>${x.error ? "—" : `<a class="pill small dark"
              href="/api/files/${state.fileId}/bundle?key=${encodeURIComponent(x.key)}${
                x.series_key ? `&series=${encodeURIComponent(x.series_key)}` : ""}"
              download>download</a>`}</td>
            <td>${x.error ? "—" : `
              <span class="save-cell">
                <input type="text" maxlength="80" placeholder="e.g. ${esc(x.label)} pooled"
                       value="${esc(state.saveNames[saveKey] || "")}"
                       data-action="save-name" data-key="${esc(saveKey)}">
                <span class="pill small" data-action="save-pooled-model"
                      data-key="${esc(x.key)}" data-series="${esc(x.series_key)}"
                      ${state.savingKey === saveKey ? "disabled" : ""}>${
                        state.savingKey === saveKey ? "saving…" : "save"}</span>
                ${nextVersionNote()}
              </span>
              ${savedFromThisRun(x.key, x.series_key)
                .map((mm) => `<div class="mono-note ok">✓ saved as <b>${esc(mm.name)}</b>${versionTag(mm)}</div>`).join("")}`}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;
}

function renderScreen21() {
  const current = (state.seriesOptions || []).find((s) => s.key === state.deSeriesKey) || (state.seriesOptions || [])[0] || { label: "(single series)" };
  const raw = state.bundleManifest;
  // On a panel the screen is a list of series and nothing is open yet, so
  // there is no manifest to wait for -- only the dialog needs one, and it
  // loads its own.
  if (!raw && !isPanel()) return `${pageHead({ title: "Download bundles" })}<div class="panel"><span class="spinner-line">assembling bundles…</span></div>`;
  // On a panel the pooled models have their OWN table below, for the same
  // reason they have one at 32-33 and 34: a pooled model is one model
  // across the pool, not a row in one series' list. So a series' table
  // holds its own configurations only.
  const base = raw || { bundles: [], multi: false };
  const m = isPanel()
    ? { ...base, bundles: (base.bundles || []).filter((b) => b.model !== GLOBAL_MODEL) }
    : base;

  const expanded = state.bundleExpanded || new Set();
  // Same move as step 34: the bundle table, the save boxes and the
  // notices are what `open` shows for a series, so they belong inside
  // the dialog -- including the save banner, which should appear where
  // the save button was pressed.
  const body = () => `
      <div class="callout-blue">One zip per model, never a shared folder. Two models can need incompatible library versions, and a user handed both in one archive will mix the artifacts — a failure that is silent, because mismatched preprocessing still produces numbers.</div>

      ${ok.length ? "" : `<div class="banner warn" style="margin-top:10px">Nothing could be assembled. Run step 34 first.</div>`}
      ${state.saveError ? `<div class="banner error" style="margin-top:10px">${esc(state.saveError)}</div>` : ""}
      ${state.saveNotice ? `<div class="banner ok" style="margin-top:10px">Saved as <b>${esc(state.saveNotice.name)}</b>${state.saveNotice.version ? ` · <b>v${esc(String(state.saveNotice.version))}</b>` : ""} — it is now in <span class="pill small dark" data-action="goto-predict">Predict</span>, and will still be there after a restart.</div>` : ""}

      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table fit-table">
          <thead><tr><th></th><th>MODEL</th><th>CONFIG</th><th>FILE</th><th>SIZE</th><th>GET</th><th>SAVE UNDER A NAME</th></tr></thead>
          <tbody>
            ${m.bundles.map((b) => {
              const open = expanded.has(b.key);
              return `
                <tr class="${b.error ? "status-not-eligible" : ""}">
                  <td>${b.error ? "⊘" : `<span class="pill small" data-action="bundle-expand" data-key="${esc(b.key)}">${open ? "hide" : "open"}</span>`}</td>
                  <td><b>${esc(b.model)}</b> · ${esc(b.variant)}</td>
                  <td>${esc(b.config)}${b.forced_override ? ` <span class="mono-note">(override)</span>` : ""}${b.recommended ? ` <span class="mono-note">· recommended</span>` : ""}</td>
                  <td class="mono-note">${esc(b.filename || b.error || "—")}</td>
                  <td>${humanBytes(b.bytes)}</td>
                  <td>${b.error ? "—" : `<a class="pill small dark" href="${bundleUrl(b.key)}" download>download</a>`}</td>
                  <td>${b.error ? "—" : `
                    <span class="save-cell">
                      <input type="text" maxlength="80" placeholder="e.g. weekly sales v1"
                             value="${esc(state.saveNames[b.key] || "")}"
                             data-action="save-name" data-key="${esc(b.key)}">
                      <span class="pill small" data-action="save-model" data-key="${esc(b.key)}"
                            ${state.savingKey === b.key ? "disabled" : ""}>${state.savingKey === b.key ? "saving…" : "save"}</span>
                      ${nextVersionNote()}
                    </span>
                    ${savedFromThisRun(b.key, m.series_key || "").map((sm) =>
                      `<div class="mono-note ok">✓ saved as <b>${esc(sm.name)}</b>${versionTag(sm)}</div>`).join("")}`}</td>
                </tr>
                ${open && !b.error ? `
                  <tr><td colspan="7">
                    <div class="mono-note">${(b.contents || []).map((f) => `<div><code>${esc(f)}</code></div>`).join("")}</div>
                  </td></tr>` : ""}`;
            }).join("")}
          </tbody>
        </table>
      </div>

      ${m.multi ? `<div class="banner" style="margin-top:10px">Downloading all of them gives a folder of independently runnable zips plus <code>comparison.csv</code>, which lists what each one scored side by side — so you can see what each bundle traded away.</div>` : ""}

      <div class="step-grid" style="margin-top:12px">
        <div class="step-card">
          <div class="step-num">WHAT RUNS, AND HOW</div>
          <div class="mono-note"><code>pip install -r requirements.txt</code>, then <code>python inference.py --data your.csv</code>. The versions are pinned exactly — not as ranges — to what the model was fitted under, and the script warns when your environment drifts from them.</div>
          <div class="mono-note">Every zip carries the training series, so <code>--mode frozen</code> reproduces the bundled reference forecast on first run and tells you whether the bundle works before you trust it with your own data.</div>
        </div>
        <div class="step-card">
          <div class="step-num">THREE THINGS THE SCRIPT REFUSES TO DO</div>
          <div class="mono-note">It never refits a statistic: every median, clip bound, scaler and trend line is read from <code>preprocessing.json</code>. It will not run on the wrong cadence, or on less history than the model's features reach back over. And it prints the origin mode and origin date on every run, because a forecast whose origin you have to infer is one that gets misread.</div>
        </div>
      </div>
`;

  const ok = m.bundles.filter((b) => !b.error);

  const downloadAll = ok.length > 1
    ? `<a class="pill dark" href="${allBundlesUrl()}" download>Download all ${ok.length} →</a>`
    : (ok.length === 1 ? `<a class="pill dark" href="${bundleUrl(ok[0].key)}" download>Download bundle →</a>` : "");
  const gtable = isPanel() ? renderPhaseGTable({
        body,
        only: (state.exportInclude || {}).series || null,
        action: "bundles-open",
        title: "35 · Bundles & saved models",
        forward: ok.length > 1
          ? `<a class="pill dark" href="${allBundlesUrl()}" download>Download all ${ok.length} →</a>`
          : (ok.length === 1 ? `<a class="pill dark" href="${bundleUrl(ok[0].key)}" download>Download bundle →</a>` : ""),
        // Being the current series is not the same as having a manifest:
        // on a panel nothing is loaded until a row is opened, and the row
        // read "bundles ready · 0 bundles assembled" in the meantime.
        status: (o) => {
          const loaded = !!raw && (raw.series_key || "") === (o.key || "");
          return {
            ready: loaded,
            badge: loaded
              ? `<span class="pill small">bundles ready</span>`
              : `<span class="pill small">open to assemble</span>`,
            detail: loaded
              ? `${ok.length} bundle${ok.length === 1 ? "" : "s"} assembled`
              : "every zip is built when you open it — that is when the models are pickled",
          };
        },
      }) : "";
  // One card per bundle on a single series: what is in it, its size, and
  // the two things you do with it -- download it, or save it under a name.
  const cards = () => `
    ${state.saveError ? `<div class="banner error">${esc(state.saveError)}</div>` : ""}
    ${state.saveNotice ? `<div class="banner ok">Saved as <b>${esc(state.saveNotice.name)}</b>${state.saveNotice.version ? ` · <b>v${esc(String(state.saveNotice.version))}</b>` : ""} — it is now in <span class="pill small dark" data-action="goto-predict">Predict</span>, and will still be there after a restart.</div>` : ""}
    ${ok.length ? "" : `<div class="banner warn">Nothing could be assembled. Run step 34 first.</div>`}
    <div class="bundle-grid">${m.bundles.map((b) => `
      <section class="bundle-card${b.recommended ? " recommended" : ""}${b.error ? " failed" : ""}">
        <div class="bundle-head">
          <div><h2 class="panel-title" style="text-transform:none;letter-spacing:0">${esc(b.model)} · ${esc(b.variant)}</h2>
            <div class="sub">${esc(b.config)}${b.forced_override ? " (override)" : ""}</div></div>
          ${b.recommended ? `<span class="status-badge eligible">recommended</span>` : b.error ? `<span class="status-badge disqualified">failed</span>` : ""}
        </div>
        ${b.error ? `<div class="sub">${esc(b.error)}</div>` : `
        <div class="bundle-stats"><div><div class="kpi-label">Size</div><div class="kpi-value" style="font-size:18px">${humanBytes(b.bytes)}</div></div>
          <div><div class="kpi-label">File</div><div class="mono-note">${esc(b.filename || "—")}</div></div></div>
        <ul class="bundle-files">${(b.contents || []).slice(0, 8).map((f) => `<li><code>${esc(f)}</code></li>`).join("")}${(b.contents || []).length > 8 ? `<li class="sub">and ${(b.contents || []).length - 8} more</li>` : ""}</ul>
        <div class="bundle-actions">
          <a class="pill small dark" href="${bundleUrl(b.key)}" download>Download</a>
          <span class="save-cell">
            <input type="text" maxlength="80" placeholder="Save as, e.g. weekly sales v1" aria-label="Name to save ${esc(b.model)} under"
                   value="${esc(state.saveNames[b.key] || "")}" data-action="save-name" data-key="${esc(b.key)}">
            <span class="pill small" data-action="save-model" data-key="${esc(b.key)}"
                  ${state.savingKey === b.key ? "disabled" : ""}>${state.savingKey === b.key ? "saving…" : "Save"}</span>
          </span>
        </div>
        ${nextVersionNote()}
        ${savedFromThisRun(b.key, m.series_key || "").map((sm) =>
          `<div class="mono-note ok">✓ saved as <b>${esc(sm.name)}</b>${versionTag(sm)}</div>`).join("")}`}
      </section>`).join("")}</div>`;
  const side = `${panel("Run it", `<div class="sub"><code>pip install -r requirements.txt</code>, then <code>python inference.py --data your.csv</code>. Versions are pinned exactly to what the model was fitted under.</div>
      <div class="sub" style="margin-top:8px"><code>--mode frozen</code> reproduces the bundled reference forecast, so you can check a bundle works before trusting it with your own data.</div>`)}
    ${panel("What the script refuses to do", `<div class="sub">It never refits a statistic — every median, clip bound, scaler and trend line is read from <code>preprocessing.json</code>. It will not run on the wrong cadence, or on less history than the model's features reach back over.</div>`)}
    <div class="note-box">One zip per model, never a shared folder: two models can need incompatible library versions.</div>`;
  return `
    ${pageHead({ title: isPanel() ? "Deployable bundles & saved models" : "Download bundles",
      lede: "Each bundle is a self-contained folder: the refit model, its frozen preprocessing and a script that forecasts from new data.",
      meta: `<div class="page-meta">${isPanel() ? "one self-contained zip per configuration" : `${esc(current.label)} · ${ok.length} bundle${ok.length === 1 ? "" : "s"}`}</div>`,
      actions: isPanel() ? "" : (ok.length > 1 ? `<a class="pill" href="${allBundlesUrl()}" download>Download all (.zip)</a>` : "") })}
    ${isPanel() ? gtable + renderPooledBundlesTable() : withSide(cards(), side)}
    ${!isPanel() && m.multi ? `<div class="note-box" style="margin-top:var(--s4)">Downloading all of them gives a folder of independently runnable zips plus <code>comparison.csv</code>, which lists what each one scored side by side.</div>` : ""}
    ${pageFoot(`<button class="pill ghost" data-action="back-to-20">← Back to refit</button>`,
      `<span class="pill" data-action="goto-predict">Predict with a saved model</span>${downloadAll}`)}
  `;
}

// ---------------------------------------------------------------- events
// ------------------------------------------------- saved models + predict
async function loadSavedModels() {
  try {
    const data = await api("/api/models");
    state.savedModels = data.models || [];
    state.savedModelsError = null;
  } catch (err) {
    state.savedModels = [];
    state.savedModelsError = err.message;
  }
  render();
}

/**
 * Save one pooled bundle under a name.
 *
 * Separate from `saveNamedModel` only because the series it belongs to is
 * NOT the series on screen: a pooled model has a zip per series in its
 * pool, and the one being saved is named by the row, not by whatever the
 * rest of Phase G happens to have open.
 */
async function savePooledModel(seriesKey, key) {
  const saveKey = `${seriesKey}|${key}`;
  const name = (state.saveNames[saveKey] || "").trim();
  if (!name) {
    state.saveError = "Give the model a name first.";
    render();
    return;
  }
  state.savingKey = saveKey;
  state.saveError = null;
  render();
  try {
    const meta = await api(`/api/files/${state.fileId}/models`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: seriesKey, key, name }),
    });
    state.saveNotice = { key: saveKey, name: meta.name, version: meta.version };
    state.saveNames[saveKey] = "";
    if (state.savedModels) state.savedModels.unshift(meta);
  } catch (err) {
    state.saveError = err.message;
  } finally {
    state.savingKey = null;
    render();
  }
}

async function saveNamedModel(key) {
  const name = (state.saveNames[key] || "").trim();
  if (!name) {
    state.saveError = "Give the model a name first.";
    render();
    return;
  }
  state.savingKey = key;
  state.saveError = null;
  render();
  try {
    const meta = await api(`/api/files/${state.fileId}/models`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: state.deSeriesKey, key, name }),
    });
    state.saveNotice = { key, name: meta.name, version: meta.version };
    state.saveNames[key] = "";
    if (state.savedModels) state.savedModels.unshift(meta);
  } catch (err) {
    state.saveError = err.message;
  } finally {
    state.savingKey = null;
    render();
  }
}

async function deleteSavedModel(id) {
  try {
    await api(`/api/models/${id}`, { method: "DELETE" });
    state.savedModels = (state.savedModels || []).filter((m) => m.id !== id);
    if (state.predictModelId === id) {
      state.predictModelId = null;
      state.predictUpload = null;
      state.predictResult = null;
    }
  } catch (err) {
    state.savedModelsError = err.message;
  }
  render();
}

async function uploadForPrediction(file) {
  if (!state.predictModelId) return;
  state.predictBusy = true;
  state.predictError = null;
  state.predictHint = "";
  state.predictResult = null;
  render();
  try {
    const fd = new FormData();
    fd.append("file", file);
    state.predictUpload = await api(`/api/models/${state.predictModelId}/upload`,
                                    { method: "POST", body: fd });
  } catch (err) {
    state.predictUpload = null;
    state.predictError = err.message;
  } finally {
    state.predictBusy = false;
    // Stay on the data screen either way: a file that failed the column
    // gate has something to read here, and one that passed still shows
    // what was checked before you press on.
    render();
  }
}

/**
 * Redraw the chart's context at a new length.
 *
 * Deliberately not a re-run: in `refit` mode running the forecast again
 * re-estimates the model's parameters, which is a great deal of work to
 * change how much history is on a chart. The forecast itself is
 * untouched -- same origin, same numbers.
 */
async function refreshHistoryTail() {
  const up = state.predictUpload;
  if (!up || !state.predictResult) return;
  const want = state.predictHistoryPoints;
  state.predictTailBusy = true;
  render();
  try {
    const res = await api(`/api/models/${state.predictModelId}/history`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ upload_id: up.upload_id, points: want }),
    });
    // A slider dragged on can land several requests; only the newest one
    // still describes what the control says.
    if (state.predictResult && want === state.predictHistoryPoints) {
      state.predictResult = { ...state.predictResult, history_tail: res.history_tail };
    }
  } catch (err) {
    // The forecast is still on screen and still correct; only the amount
    // of context could not be widened. Say that, rather than reporting a
    // bare HTTP status against a forecast that did not fail.
    state.predictError = /\(40[45]\)/.test(err.message)
      ? "Couldn't widen the history: this server is older than the page (no /history endpoint). "
        + "Restart the app from the same build, or re-run the forecast."
      : `Couldn't widen the history: ${err.message}`;
  } finally {
    state.predictTailBusy = false;
    render();
  }
}

async function runPrediction() {
  const up = state.predictUpload;
  if (!up || !up.check.ok) return;
  state.predictBusy = true;
  state.predictError = null;
  state.predictHint = "";
  render();
  try {
    // Ask for the widest history the control can show, once. Every slider
    // position below it is then a slice of what is already here -- no
    // request, no latency, and nothing to fail. (It also means a server
    // without the /history endpoint -- an older build left running under a
    // newer page -- cannot break the control: that call is now only a
    // fallback for results fetched before this.)
    const body = { upload_id: up.upload_id, mode: state.predictMode,
                   history_points: HISTORY_POINTS_MAX };
    if (state.predictHorizon) body.horizon = Number(state.predictHorizon);
    const res = await api(`/api/models/${state.predictModelId}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      state.predictResult = res;
      if (res.online && res.model) state.onlineState[res.model.id] = { available: true, ...res.online };
    } else {
      state.predictResult = null;
      state.predictError = res.error || "The forecast failed.";
      state.predictHint = res.hint || "";
    }
  } catch (err) {
    state.predictResult = null;
    state.predictError = err.message;
  } finally {
    state.predictBusy = false;
    render();
  }
}

function downloadForecastCsv() {
  const r = state.predictResult;
  if (!r || !r.csv) return;
  const blob = new Blob([r.csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `forecast_${(r.model.name || "model").replace(/[^A-Za-z0-9._-]+/g, "_")}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** The column gate, rendered as what it is: a pass, a caveat or a stop. */
function renderColumnCheck(check) {
  const kind = !check.ok ? "error" : check.exact ? "ok" : "warn";
  const glyph = !check.ok ? "✕" : check.exact ? "✓" : "!";
  const lists = [];
  if (check.missing_required.length)
    lists.push(`<div><span class="dv-line">MISSING · REQUIRED</span> ${check.missing_required.map((c) => `<code>${esc(c)}</code>`).join(" ")}</div>`);
  if (check.missing_other.length)
    lists.push(`<div><span class="dv-line">MISSING · NOT READ</span> ${check.missing_other.map((c) => `<code>${esc(c)}</code>`).join(" ")}</div>`);
  if (check.extra.length)
    lists.push(`<div><span class="dv-line">EXTRA · IGNORED</span> ${check.extra.map((c) => `<code>${esc(c)}</code>`).join(" ")}</div>`);
  return `
    <div class="check-box ${kind}">
      <div class="check-head"><span class="check-glyph">${glyph}</span> ${esc(check.message)}</div>
      ${lists.length ? `<div class="mono-note" style="margin-top:6px">${lists.join("")}</div>` : ""}
      <div class="mono-note" style="margin-top:6px">
        Trained on ${check.expected.length} column${check.expected.length === 1 ? "" : "s"}:
        ${check.expected.map((c) => `<code>${esc(c)}</code>`).join(" ")}
      </div>
    </div>`;
}

/**
 * The forecast, with the history it was made from.
 *
 * A forecast drawn on its own is three points with no scale: whether
 * 1764 continues the series or breaks it is exactly the question, and the
 * chart used to leave it unanswered. The tail comes from the bundle's own
 * `build_history`, so it is the series the model actually forecast from
 * -- duplicates aggregated, calendar grid filled, stored clip bounds
 * applied -- not the raw rows of the uploaded file.
 *
 * The two lines are joined only when the forecast really does start after
 * the history ends. In `frozen` mode it does not: the origin is held at
 * the training end, so the forecast overlaps the history it is being
 * compared against, and a connector between them would draw a step that
 * is not in the data.
 */
// Mirrors registry.HISTORY_TAIL_MIN/MAX. Fewer than five is not a series;
// more than twenty crowds a short forecast off its own chart.
const HISTORY_POINTS_MIN = 5;
const HISTORY_POINTS_MAX = 20;

/* ===================================================== rolling a forecast up
 * Coarser than the model, never finer.
 *
 * An hourly forecast can be read as days, weeks, months, quarters or
 * years, because each of those is a sum (or a mean) of hours the model
 * already produced. The reverse cannot be done at all: a monthly model
 * has no information about individual days, and splitting its number
 * twelve ways would invent a shape it never estimated. So the control
 * offers the model's own cadence and everything above it, and going back
 * down means returning to a level you came from -- not manufacturing one.
 */
const CADENCE_ORDER = ["hourly", "daily", "weekly", "monthly", "quarterly", "yearly"];

const ROLLUP_LABELS = {
  hourly: "hourly", daily: "daily", weekly: "weekly",
  monthly: "monthly", quarterly: "quarterly", yearly: "yearly",
};

/**
 * A timestamp, read as UTC.
 *
 * `new Date("2025-01-31 07:00")` is parsed in the BROWSER's zone by V8 --
 * only the `T` form is specified as UTC -- so a stamp written with a space
 * lands in the previous day's bucket west of Greenwich and the same day's
 * bucket east of it. Which quarter a row belongs to must not depend on
 * where the person reading it happens to be sitting.
 */
function parseStamp(value) {
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? null : value;
  const t = String(value).trim();
  const m = t.match(/^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?/);
  if (m) {
    return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] || 0), +(m[5] || 0), +(m[6] || 0)));
  }
  const d = new Date(t);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** The bucket a timestamp belongs to at `level`: { key, label, start }. */
function rollupBucket(value, level) {
  const d = parseStamp(value);
  if (!d) return null;
  const iso = (t) => t.toISOString().slice(0, 10);
  const Y = d.getUTCFullYear(), M = d.getUTCMonth(), D = d.getUTCDate();
  const mm = String(M + 1).padStart(2, "0");
  switch (level) {
    case "hourly": {
      const s = new Date(Date.UTC(Y, M, D, d.getUTCHours()));
      return { key: s.toISOString(), label: `${iso(s)} ${String(d.getUTCHours()).padStart(2, "0")}:00`, start: s };
    }
    case "daily": {
      const s = new Date(Date.UTC(Y, M, D));
      return { key: iso(s), label: iso(s), start: s };
    }
    case "weekly": {
      // ISO weeks, so a week runs Monday to Sunday wherever the data starts.
      const s = new Date(Date.UTC(Y, M, D));
      s.setUTCDate(s.getUTCDate() - ((s.getUTCDay() + 6) % 7));
      return { key: iso(s), label: `w/c ${iso(s)}`, start: s };
    }
    case "monthly":
      return { key: `${Y}-${mm}`, label: `${Y}-${mm}`, start: new Date(Date.UTC(Y, M, 1)) };
    case "quarterly": {
      const q = Math.floor(M / 3);
      return { key: `${Y}-Q${q + 1}`, label: `${Y} Q${q + 1}`, start: new Date(Date.UTC(Y, q * 3, 1)) };
    }
    case "yearly":
      return { key: String(Y), label: String(Y), start: new Date(Date.UTC(Y, 0, 1)) };
    default:
      return null;
  }
}

/**
 * The start of the native period immediately before or after `date`.
 *
 * This is what decides whether an end bucket is partial, and it has to be
 * calendar arithmetic rather than "minus the median gap". A month-end
 * monthly series steps by 28 to 31 days: 2010-01-31 minus 30 days is
 * 2010-01-01, still inside Q1, which would call the first quarter partial
 * on every month-end file ever uploaded. Stepping a MONTH back from
 * January lands in December, in the previous quarter, which is the truth.
 *
 * `dows` is the set of weekdays the data actually uses. A weekday-only
 * daily file has no Saturday, so the day after a Friday is the following
 * Monday -- without this, every complete Mon-Fri week would be reported as
 * missing its weekend.
 */
function nativeNeighbour(date, native, dir, dows) {
  const d = new Date(date.getTime());
  switch (native) {
    case "hourly":
      d.setUTCHours(d.getUTCHours() + dir);
      return d;
    case "daily":
      for (let i = 0; i < 8; i += 1) {
        d.setUTCDate(d.getUTCDate() + dir);
        if (!dows || !dows.size || dows.has(d.getUTCDay())) return d;
      }
      return d;
    case "weekly":
      d.setUTCDate(d.getUTCDate() + 7 * dir);
      return d;
    case "monthly":
      return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + dir, 1));
    case "quarterly":
      return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 3 * dir, 1));
    case "yearly":
      return new Date(Date.UTC(d.getUTCFullYear() + dir, 0, 1));
    default:
      return null;
  }
}

/** Step 7's duplicate-timestamp rule, applied to a bucket of periods. */
function combineValues(values, how) {
  const n = values.length;
  if (!n) return null;
  switch (how) {
    case "mean": return values.reduce((s, v) => s + v, 0) / n;
    case "median": {
      const s = [...values].sort((a, b) => a - b);
      return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
    }
    case "min": return Math.min(...values);
    case "max": return Math.max(...values);
    case "first": return values[0];
    case "last": return values[n - 1];
    default: return values.reduce((s, v) => s + v, 0);
  }
}

const AGG_VERB = {
  sum: "summed", mean: "averaged", median: "taken as a median",
  min: "taken as a minimum", max: "taken as a maximum",
  first: "taken as the first value", last: "taken as the last value",
};

/**
 * Group rows into `level` buckets, combining values by the model's own
 * aggregation rule.
 *
 * `partial` marks a bucket the series does not cover end to end -- a
 * quarter holding two of its three months, say. Only the first and last
 * bucket can be partial: in between, the series is on the model's own
 * calendar grid with no holes, because the bundle reindexed it onto that
 * grid before forecasting. So the test is whether the native period just
 * outside each end would have fallen in the same bucket.
 *
 * `nActual` / `nForecast` record what a bucket is made of, because the
 * bucket the forecast starts in usually holds observed periods too, and a
 * quarterly total that is two months of history plus one month of
 * forecast should say so rather than pass as either.
 */
function rollUp(rows, level, how, native) {
  const stamped = rows
    .map((r) => ({ ...r, at: parseStamp(r.date) }))
    .filter((r) => r.at && Number.isFinite(r.value));
  if (!stamped.length) return [];
  stamped.sort((a, b) => a.at - b.at);

  const dows = native === "daily" ? new Set(stamped.map((r) => r.at.getUTCDay())) : null;
  const min = stamped[0].at, max = stamped[stamped.length - 1].at;
  const firstKey = rollupBucket(min, level).key;
  const lastKey = rollupBucket(max, level).key;
  const before = nativeNeighbour(min, native, -1, dows);
  const after = nativeNeighbour(max, native, +1, dows);
  const headPartial = !!before && rollupBucket(before, level).key === firstKey;
  const tailPartial = !!after && rollupBucket(after, level).key === lastKey;

  const buckets = new Map();
  stamped.forEach((r) => {
    const b = rollupBucket(r.at, level);
    if (!b) return;
    if (!buckets.has(b.key)) {
      buckets.set(b.key, { key: b.key, label: b.label, values: [], nActual: 0, nForecast: 0 });
    }
    const bucket = buckets.get(b.key);
    bucket.values.push(r.value);
    if (r.kind === "actual") bucket.nActual += 1; else bucket.nForecast += 1;
  });

  return [...buckets.values()]
    .sort((a, b) => (a.key < b.key ? -1 : 1))
    .map((b) => ({
      date: b.label,
      key: b.key,
      value: combineValues(b.values, how),
      n: b.values.length,
      nActual: b.nActual,
      nForecast: b.nForecast,
      partial: (b.key === firstKey && headPartial) || (b.key === lastKey && tailPartial),
    }));
}

/** Levels at or above the model's own cadence. Finer is not offered. */
function rollupLevelsFor(cadence) {
  const i = CADENCE_ORDER.indexOf(cadence);
  return i === -1 ? [] : CADENCE_ORDER.slice(i);
}

function renderForecastChart(rows, targetLabel, history, opts = {}) {
  const hist = (history || []).filter((h) => h && Number.isFinite(h.value));
  const k = hist.length;

  // Both series are indexed into the union of their dates, not laid end to
  // end. Concatenating them put a frozen-mode forecast -- which starts at
  // the training origin, before the end of an extended file -- to the
  // RIGHT of history that happened after it, and the x axis read
  // "Nov · Apr · Mar". The axis has to be time, whatever the mode.
  const labels = [...new Set([...hist.map((h) => h.date), ...rows.map((r) => r.date)])].sort();
  const at = new Map(labels.map((d, i) => [d, i]));
  const originIdx = at.get(rows[0].date);
  const joins = k > 0 && originIdx === at.get(hist[k - 1].date) + 1;

  const histPts = hist.map((h) => [at.get(h.date), h.value]);
  const fcPts = rows.map((r) => [at.get(r.date), r.forecast]);
  if (joins) fcPts.unshift([at.get(hist[k - 1].date), hist[k - 1].value]);

  const hasBand = rows.some((r) => r.upper !== null && r.lower !== null);
  const band = hasBand ? rows.map((r) => [at.get(r.date), r.upper, r.lower]) : null;

  const series = [];
  if (k) series.push({ points: histPts, color: "var(--series-1)", label: "history", width: 2 });
  series.push({ points: fcPts, band, color: "var(--series-2)", label: "forecast", width: 2.5 });

  const first = parseStamp(labels[0]), last = parseStamp(labels[labels.length - 1]);
  const spansMonths = !!(first && last) && (last - first) / 86400000 > 120;

  const svg = lineChart({
    series,
    labels,
    hover: true,
    // The origin sits between the last observed period and the first
    // forecast one, not on top of either.
    rules: k ? [{ x: joins ? originIdx - 0.5 : originIdx }] : [],
    // Rolled-up labels ("2025 Q1", "w/c 2025-01-06") are already the name
    // of the period, so the caller passes them through untouched rather
    // than letting a date formatter make "Invalid Date" of them.
    xFormat: opts.xFormat || (spansMonths ? shortDate : dayDate),
    height: 230,
    yTitle: targetLabel || "forecast",
  });

  const unit = opts.unit || "period";
  const keys = [];
  if (k) keys.push({ color: "var(--series-1)", label: opts.histLabel || `history (last ${k})` });
  keys.push({ color: "var(--series-2)", label: opts.fcLabel || "point forecast" });
  if (hasBand) keys.push({ color: "color-mix(in srgb, var(--series-2) 26%, transparent)", label: "95% interval" });

  return chartCard({
    title: opts.title || "Forecast",
    sub: opts.sub || (k
      ? `${rows.length} ${unit}${rows.length === 1 ? "" : "s"} ahead, against the last ${k} observed`
      : `${rows.length} ${unit}${rows.length === 1 ? "" : "s"} ahead of the last observed row`),
    svg,
    legend: chartLegend(keys),
  });
}

/**
 * How much history a saved model needs before it may forecast.
 *
 * The number is the bundle's own `min_history_rows`, enforced by its
 * `check_history` at forecast time. It was invisible until now: the only
 * way to learn that a model reads 48 periods back was to upload 30 rows
 * and read the refusal.
 */
function historyNeedCell(m) {
  const need = m.min_history_rows;
  if (need === null || need === undefined) return "—";
  return `≥ ${esc(String(need))} periods`;
}

function historyNeedNote(m) {
  const need = m.min_history_rows;
  if (need === null || need === undefined) return "";
  return ` · needs at least <b>${esc(String(need))}</b> periods of ${esc(m.frequency || "")} history`
    + ` (its features reach back ${esc(String(need - 1))})`;
}

/**
 * The row count is a heads-up, not a verdict. The bundle counts periods
 * AFTER putting the series back on its calendar grid, so a gappy file can
 * carry more periods than it has rows -- refusing here on the raw count
 * would refuse files that would have run.
 */
function renderHistoryCheck(h) {
  if (!h || !h.message) return "";
  return `<div class="banner ${h.short ? "warn" : "ok"}" style="margin-top:8px">${esc(h.message)}</div>`;
}

/**
 * Third gate on the data screen: are these dates the cadence the model
 * was trained on, read the way the bundle will read them?
 *
 * A first-of-month series re-exported day-first parses month-first as
 * twelve consecutive days in January. The bundle catches that, but only
 * at run time and only as "steps by 1 day", which blames the cadence of
 * a file that is perfectly monthly. This says which of the two it is,
 * before Run is pressed.
 */
function renderDateCheck(d) {
  if (!d || !d.message) return "";
  const tone = d.severity === "ok" ? "ok" : d.severity === "flipped" ? "error" : "warn";
  return `<div class="banner ${tone}" style="margin-top:8px">${esc(d.message)}</div>`;
}

// =========================================================== projects ===
/**
 * Projects: named workspaces that hold training runs.
 *
 * A run started inside a project is written to disk as it goes -- the
 * server keeps its session, this keeps the wizard's own state -- so it
 * can be closed and picked up again at the step it was left on, after a
 * browser reload or a server restart. A run started outside one behaves
 * exactly as before: in memory, gone with the server.
 *
 * What does not survive a restart is a job that was RUNNING: its thread
 * lived in the old process. On resume the screen comes back without it
 * and the job can be started again. A job that is still alive (only the
 * browser was closed) is polled again and lands as normal.
 */

// Wizard state that is not the run's own: UI chrome, the predict flow, the
// project screens, and anything only meaningful while a request is open.
const RUN_STATE_SKIP = new Set([
  "theme", "busy", "fatalError", "pollWarning", "renderError", "pollLost", "seriesSwitching",
  "savedModels", "savedModelsError", "saveNames", "savingKey", "saveNotice", "saveError",
  "projectId", "runProjectName", "project", "projects", "projectsError", "projectDraft",
  "projectEdit", "projectBusy", "runOpening", "holidayCountries",
]);

function isRunStateKey(k) {
  return !RUN_STATE_SKIP.has(k) && !k.startsWith("predict")
    && !k.endsWith("Progress") && !k.endsWith("Timing");
}

/** JSON of the run's state. Sets are tagged so they come back as Sets. */
function runSnapshot() {
  const out = {};
  for (const [k, v] of Object.entries(state)) if (isRunStateKey(k)) out[k] = v;
  return JSON.stringify(out, (_k, v) => (v instanceof Set ? { __set__: [...v] } : v));
}

function reviveSets(_k, v) {
  return v && typeof v === "object" && !Array.isArray(v)
    && Array.isArray(v.__set__) && Object.keys(v).length === 1 ? new Set(v.__set__) : v;
}

// Every running job a run can have, and the poller that follows it.
const JOB_POLLERS = [
  ["fitJobId", "fit", (g) => pollFitStatus(g)],
  ["fitAllJobId", "fitAll", (g) => pollFitAllStatus(g)],
  ["tuneJobId", "tune", (g) => pollTuneStatus(g)],
  ["tuneAllJobId", "tuneAll", (g) => pollTuneAllStatus(g)],
  ["refitJobId", "refit", (g) => pollRefitStatus(g)],
  ["panelRefitJobId", "refit", (g) => pollPanelRefit(g)],
];

let runSaveTimer = null;
let lastSavedSnapshot = null;

/** Called after every render; writes at most once per pause in activity. */
function scheduleRunSave() {
  if (!state.projectId || !state.fileId || state.runOpening) return;
  clearTimeout(runSaveTimer);
  runSaveTimer = setTimeout(saveRunState, 700);
}

async function saveRunState() {
  // Only from a wizard screen: the run is resumed at the screen it was
  // saved on, and "the projects list" is not a place in a run.
  if (!state.projectId || !state.fileId || !stepForScreen(state.screen)) return;
  const snap = runSnapshot();
  if (snap === lastSavedSnapshot) return;
  const st = stepForScreen(state.screen);
  const reached = ALL_STEPS[Math.max(0, state.maxPos || 0)];
  const progress = {
    screen: state.screen, step_n: st.n, step_label: st.label, phase: st.phase,
    max_step_n: reached ? reached.n : st.n,
  };
  try {
    await api(`/api/projects/${state.projectId}/runs/${state.fileId}/ui`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: `{"ui":${snap},"progress":${JSON.stringify(progress)}}`,
    });
    lastSavedSnapshot = snap;
  } catch (_) {
    /* the next render tries again; a missed save costs one screen at most */
  }
}

/** A clean wizard for `projectId` (null: a scratch run, saved nowhere). */
function freshWizard(projectId) {
  // Retire every poll chain the previous run had going, or its results
  // would land in this one.
  Object.keys(pollGen).forEach((k) => { pollGen[k] += 1; });
  clearTimeout(runSaveTimer);
  const keep = {
    theme: state.theme,
    projects: state.projects,
    project: state.project,
    projectDraft: state.projectDraft,
    savedModels: state.savedModels,
    savedModelsError: state.savedModelsError,
  };
  const runProjectName = projectId && state.project ? state.project.name : null;
  Object.assign(state, JSON.parse(JSON.stringify(INITIAL_STATE)), keep,
                { projectId, runProjectName, screen: 1 });
  lastSavedSnapshot = null;
}

async function loadProjects() {
  state.projectsError = null;
  try {
    const data = await api("/api/projects");
    state.projects = data.projects;
  } catch (err) {
    state.projectsError = err.message;
    if (state.projects === null) state.projects = [];
  }
  render();
}

async function loadProject(id) {
  try {
    state.project = await api(`/api/projects/${encodeURIComponent(id)}`);
  } catch (err) {
    state.projectsError = err.message;
    state.screen = 50;
    loadProjects();
  }
  render();
}

function openProject(id) {
  state.projectsError = null;
  state.projectEdit = null;
  if (!state.project || state.project.id !== id) state.project = null;
  state.screen = 51;
  render();
  loadProject(id);
}

async function createProject() {
  const name = state.projectDraft.name.trim();
  if (!name) {
    state.projectsError = "Give the project a name.";
    render();
    return;
  }
  state.projectBusy = true;
  state.projectsError = null;
  render();
  try {
    const p = await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.projectDraft),
    });
    state.projectDraft = { name: "", description: "" };
    state.projects = null;
    state.project = p;
    state.screen = 51;
  } catch (err) {
    state.projectsError = err.message;
  } finally {
    state.projectBusy = false;
    render();
  }
}

async function saveProjectEdit() {
  state.projectBusy = true;
  render();
  try {
    state.project = await api(`/api/projects/${state.project.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.projectEdit),
    });
    if (state.projectId === state.project.id) state.runProjectName = state.project.name;
    state.projectEdit = null;
    state.projectsError = null;
    state.projects = null;
  } catch (err) {
    state.projectsError = err.message;
  } finally {
    state.projectBusy = false;
    render();
  }
}

async function deleteProject() {
  const p = state.project;
  if (!window.confirm(`Delete the project "${p.name}" and its ${p.runs.length} run(s)?\n\n`
      + "Saved models are kept -- delete those from Predict if you no longer want them.")) return;
  try {
    await api(`/api/projects/${p.id}`, { method: "DELETE" });
    if (state.projectId === p.id) freshWizard(null);
    state.project = null;
    state.screen = 50;
    loadProjects();
  } catch (err) {
    state.projectsError = err.message;
    render();
  }
}

function startProjectRun() {
  freshWizard(state.project.id);
  render();
}

async function resumeRun(fileId) {
  const project = state.project;
  if (state.fileId === fileId && state.projectId === project.id) {
    // Already the open run: go back to where it is, nothing to reload.
    const saved = project.runs.find((r) => r.file_id === fileId);
    state.screen = saved && stepForScreen(saved.screen) ? saved.screen : 1;
    render();
    return;
  }
  state.runOpening = fileId;
  state.projectsError = null;
  render();
  let data;
  try {
    data = await api(`/api/projects/${project.id}/runs/${fileId}/open`, { method: "POST" });
  } catch (err) {
    state.runOpening = null;
    state.projectsError = err.message;
    render();
    return;
  }
  freshWizard(project.id);
  if (data.ui) Object.assign(state, JSON.parse(JSON.stringify(data.ui), reviveSets));
  state.fileId = fileId;
  state.filename = state.filename || data.run.filename;
  state.sizeLabel = state.sizeLabel || data.run.size_label;
  state.busy = false;
  // A job the server no longer has is not running, whatever the saved
  // state says; the screen offers to start it again instead.
  const live = new Set(data.live_jobs || []);
  JOB_POLLERS.forEach(([key]) => { if (state[key] && !live.has(state[key])) state[key] = null; });
  if (!stepForScreen(state.screen)) state.screen = 1;
  state.runOpening = null;
  lastSavedSnapshot = runSnapshot();
  render();
  JOB_POLLERS.forEach(([key, kind, poll]) => {
    if (state[key]) {
      state.busy = true;
      poll(++pollGen[kind]);
    }
  });
}

async function deleteRun(fileId, name) {
  if (!window.confirm(`Delete the run on "${name}"? Its progress cannot be recovered.`)) return;
  try {
    await api(`/api/projects/${state.project.id}/runs/${fileId}`, { method: "DELETE" });
    if (state.fileId === fileId) freshWizard(null);
    state.screen = 51;
    loadProject(state.project.id);
  } catch (err) {
    state.projectsError = err.message;
    render();
  }
}

function fmtWhen(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

/** Which project the open run belongs to, on every wizard screen. */
function projectTag() {
  if (!state.fileId) return "";
  return state.projectId
    ? `<span class="tag project-tag" title="saved as you go — resume it from the project">${esc(state.runProjectName || "project")}</span>`
    : `<span class="tag" title="not in a project: this run is lost when the server stops">unsaved run</span>`;
}

/** 50 -- every project, and the form for a new one. */
function renderProjects() {
  const list = state.projects;
  const cards = list === null
    ? `<span class="spinner-line">loading projects…</span>`
    : list.length === 0
      ? `<p class="mono-note">No projects yet. Make one with the form alongside — every training run inside it is
           saved as you go.</p>`
      : `<div class="proj-grid">${list.map((p) => `
          <button class="proj-card" data-action="project-open" data-id="${esc(p.id)}">
            <span class="proj-card-name">${esc(p.name)}</span>
            ${p.description ? `<span class="proj-card-desc">${esc(p.description)}</span>` : ""}
            <span class="proj-card-meta">
              ${p.run_count} run${p.run_count === 1 ? "" : "s"} ·
              ${p.model_count || 0} saved model${p.model_count === 1 ? "" : "s"} ·
              ${esc(fmtWhen(p.last_activity))}
            </span>
          </button>`).join("")}</div>`;

  const runs = (list || []).reduce((a, p) => a + (p.run_count || 0), 0);
  const saved = (list || []).reduce((a, p) => a + (p.model_count || 0), 0);
  return `
    ${pageHead({ title: "Projects", eyebrow: "Train",
      lede: "Each project keeps its runs, saved models and plans together. Every run is saved as you go and resumes at the step you left it." })}
    ${list ? kpiStrip([
      { label: "Projects", value: fmtNum(list.length) },
      { label: "Runs", value: fmtNum(runs) },
      { label: "Saved models", value: fmtNum(saved) },
    ]) : ""}
    ${state.projectsError ? `<div class="banner error">${esc(state.projectsError)}</div>` : ""}
    ${withSide(panel("Your projects", cards), panel("New project", `
      <div class="proj-form stack">
        <label>Name
          <input type="text" maxlength="80" placeholder="e.g. Store demand 2026"
                 value="${esc(state.projectDraft.name)}" data-action="project-draft-name">
        </label>
        <label><span>Description <span class="proj-optional">· optional</span></span>
          <input type="text" maxlength="500" placeholder="what is being forecast, for whom"
                 value="${esc(state.projectDraft.description)}" data-action="project-draft-desc">
        </label>
        <button class="pill dark" data-action="project-create" ${state.projectBusy ? "disabled" : ""}>
          ${state.projectBusy ? "creating…" : "Create project"}</button>
      </div>`))}
    ${pageFoot(`<button class="pill ghost" data-action="go-home">← Start</button>`,
      `<button class="pill" data-action="project-scratch-run"
                title="nothing is written to disk; the run is lost when the server stops">
          Train without a project →</button>`)}`;
}

/** 51 -- one project: its runs, to resume or start, and its saved models. */
function renderProject() {
  const p = state.project;
  if (!p) return `${pageHead({ title: "Project", eyebrow: "Train" })}<div class="panel"><span class="spinner-line">loading project…</span></div>`;
  const ed = state.projectEdit;

  const header = ed
    ? `<div class="proj-form">
        <label>Name <input type="text" maxlength="80" value="${esc(ed.name)}" data-action="project-edit-name"></label>
        <label>Description <input type="text" maxlength="500" value="${esc(ed.description)}" data-action="project-edit-desc"></label>
        <span class="proj-form-actions">
          <button class="pill dark" data-action="project-edit-save" ${state.projectBusy ? "disabled" : ""}>Save</button>
          <button class="pill ghost" data-action="project-edit-cancel">Cancel</button>
        </span>
      </div>`
    : "";

  const runRows = p.runs.length
    ? p.runs.map((r) => {
        const isOpen = state.fileId === r.file_id && state.projectId === p.id;
        const opening = state.runOpening === r.file_id;
        return `<tr class="${isOpen ? "row-picked" : ""}">
          <td><b>${esc(r.filename)}</b><div class="mono-note">${esc(r.size_label || "")}${isOpen ? " · open now" : ""}</div></td>
          <td>Step ${esc(String(r.step_n ?? 1))} · ${esc(r.step_label || "Upload file")}
            <div class="mono-note">${esc(r.phase || "")}</div></td>
          <td class="mono-note">step ${esc(String(r.max_step_n ?? r.step_n ?? 1))} of ${ALL_STEPS.length}</td>
          <td class="mono-note">${r.model_versions && r.model_versions.length
            ? r.model_versions.map((mv) => `${esc(mv.name)}${versionTag(mv)}`).join(", ")
            : r.models && r.models.length ? r.models.map(esc).join(", ") : "—"}</td>
          <td class="mono-note">${esc(fmtWhen(r.updated_at))}</td>
          <td class="proj-run-actions">
            <button class="pill small ${r.resumable ? "dark" : ""}" data-action="run-resume" data-id="${esc(r.file_id)}"
                    ${r.resumable && !state.runOpening ? "" : "disabled"}
                    title="${r.resumable ? "" : "nothing was saved for this run"}">
              ${opening ? "opening…" : isOpen ? "Continue" : "Resume"}</button>
            <button class="pill small ghost" data-action="run-delete" data-id="${esc(r.file_id)}"
                    data-name="${esc(r.filename)}">delete</button>
          </td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="6" class="mono-note">No runs yet. Start one — it is saved after every step.</td></tr>`;

  const models = p.models.length
    ? `<ul class="home-model-list">${p.models.map((m) => `
        <li><span class="home-model-name">${esc(m.name)}${versionTag(m)}</span>
          <span class="home-model-meta">${esc(m.model || "")} · ${esc(m.frequency || "")} · from ${esc(m.source_filename || "—")}</span></li>`).join("")}</ul>`
    : `<p class="mono-note">None yet. A run's last step saves its models here, and Predict can use them.</p>`;

  return `
    ${pageHead({ title: ed ? "Edit project" : p.name, eyebrow: "Train · project",
      lede: ed ? "" : (p.description ? esc(p.description) : "created " + esc(fmtWhen(p.created_at))),
      actions: ed ? "" : `<button class="pill ghost small" data-action="project-edit">Edit</button>
          <button class="pill ghost small" data-action="project-delete">Delete</button>
          <button class="pill dark" data-action="project-new-run">+ New training run</button>` })}
    ${ed ? panel("", header) : ""}
    ${state.projectsError ? `<div class="banner error">${esc(state.projectsError)}</div>` : ""}
    ${kpiStrip([
      { label: "Runs", value: fmtNum(p.runs.length) },
      { label: "Saved models", value: fmtNum(p.models.length) },
      { label: "Last activity", html: `<span style="font-size:18px">${esc(fmtWhen(p.last_activity || p.created_at))}</span>` },
    ])}
    ${withSide(panel("Runs", `<div class="elig-table-wrap tw">
        <table class="elig-table fit-table">
          <thead><tr><th>File</th><th>Left at</th><th>Furthest</th><th>Saved models</th><th>Updated</th><th></th></tr></thead>
          <tbody>${runRows}</tbody>
        </table>
      </div>
      <div class="sub panel-pad">A fit, tune or refit still running when the server stops cannot be resumed — its run comes back at that step, ready to start it again.</div>`, { flush: true }),
      panel("Saved models", models))}
    ${pageFoot(`<button class="pill ghost" data-action="goto-projects">← All projects</button>`,
      p.models.length ? `<button class="pill" data-action="goto-predict">Predict with a saved model →</button>` : "")}`;
}

// ============================================================ landing ===
/**
 * The front door: train, or predict with something already trained.
 *
 * Before this, opening the tool dropped you straight onto step 1's
 * dropzone, and the only route to a saved model was a rail entry below 35
 * steps you had not done yet. The two things this tool does are now the
 * two things on screen.
 *
 * Every number here is read off real state -- the pipeline definition and
 * the saved-model store -- rather than typed into the copy, so it cannot
 * drift away from what the app actually does.
 */
function renderHome() {
  const models = state.savedModels;
  const count = models === null ? null : models.length;
  const recent = (models || []).slice(0, 3);

  const predictBody = models === null
    ? `<span class="spinner-line">looking for saved models…</span>`
    : count === 0
      ? `<p class="home-card-note">No saved models yet. Train one first — the last step saves it under
         a name, and it stays on disk across restarts.</p>`
      : `<ul class="home-model-list">
          ${recent.map((m) => `
            <li>
              <span class="home-model-name">${esc(m.name)}${versionTag(m)}</span>
              <span class="home-model-meta">${esc(m.model || "")} · ${esc(m.frequency || "")}
                ${m.min_history_rows ? ` · needs ≥ ${esc(String(m.min_history_rows))} periods` : ""}</span>
            </li>`).join("")}
         </ul>
         ${count > recent.length ? `<p class="home-card-note">and ${count - recent.length} more</p>` : ""}`;

  // The same seven phases the top bar's stepper shows, so the page that
  // introduces the run names its parts the way the run itself does.
  const phaseChips = PHASES.map((ph, i) => {
    const tabs = phaseTabs(ph);
    const count = tabs.length;
    return `<div class="home-phase">
      <span class="home-phase-k">${i + 1}</span>
      <span class="home-phase-n">${esc(ph.label)}</span>
      <span class="home-phase-c">${count} screen${count === 1 ? "" : "s"}</span>
    </div>`;
  }).join("");

  return `
  <div class="home">
    <header class="home-hero">
      <div class="home-hero-copy">
        <div class="home-brand-row">
          <div class="home-brand"><svg class="brand-mark" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="7"/><path d="M6 17 L11 11 L15 14 L20 8"/></svg> Forecast Studio</div>
          ${themeToggle()}
        </div>
        <h1>A forecast you can hand to someone else.</h1>
        <p class="home-sub">
          ${ALL_STEPS.length} steps from a raw file to a deployable bundle — the split, the leakage
          rules, the model gate and the metrics all shown rather than assumed. Nothing is filled,
          clipped or fitted without a screen saying so first.
        </p>
      </div>
      ${homeHeroArt()}
    </header>

    <div class="home-choices">
      <button class="home-card" data-action="home-train">
        <span class="home-card-top">
          <span class="home-card-icon">${ICON_TRAIN}</span>
          <span class="home-card-kicker">Start here</span>
        </span>
        <h2>Train a model</h2>
        <p>Work inside a project: every run is saved as it goes and resumes at the step you left it.
           Upload a history file. Confirm what each column is, watch the cleaning and the profiling,
           lock a split, then fit and validate on rolling origins. Ends with a zip that forecasts
           offline — its own <code>inference.py</code>, every fitted statistic frozen beside it.</p>
        <p class="home-card-note">csv · tsv · xls · xlsx · json · parquet — one date column and one
           numeric target is the minimum; group keys and regressors are optional.</p>
        ${homeFlow(["Pick or create a project", "Upload, clean, profile, split", "Fit, validate, export"])}
        <span class="home-card-cta">Open projects <span class="arr">→</span></span>
      </button>

      <button class="home-card" data-action="home-predict">
        <span class="home-card-top">
          <span class="home-card-icon alt">${ICON_PREDICT}</span>
          <span class="home-card-kicker">${count === null ? "saved models" : count === 0 ? "nothing saved yet" : `${count} saved`}</span>
        </span>
        <h2>Predict new values</h2>
        <p>Run a model you already trained against a new file. Its columns are checked against the
           training file before anything runs, and the bundle refuses rather than filling a short
           history from stored medians.</p>
        ${predictBody}
        ${homeFlow(PREDICT_STEPS.map((st) => st.label))}
        <span class="home-card-cta">Open saved models <span class="arr">→</span></span>
      </button>
    </div>

    <section class="home-pipeline">
      <div class="home-pipeline-head">
        <h3>What a training run walks through</h3>
        <span class="mono-note">${PHASES.length} phases · ${ALL_STEPS.length} steps</span>
      </div>
      <div class="home-phases">${phaseChips}</div>
    </section>

    <section class="home-facts">
      ${HOME_FACTS.map((f) => `
        <div class="home-fact">
          <div class="home-fact-k">${esc(f.k)}</div>
          <div class="home-fact-v">${f.v}</div>
        </div>`).join("")}
    </section>
  </div>`;
}

/** The three screens each route actually has, named as they are named. */
function homeFlow(steps) {
  return `<ol class="home-flow">
    ${steps.map((t) => `<li>${esc(t)}</li>`).join("")}
  </ol>`;
}

/**
 * Facts, not claims. Each one is something the code does, stated where
 * someone deciding whether to use this can see it.
 */
const HOME_FACTS = [
  { k: "Runs where you run it",
    v: "A local Flask server and a browser. The file you upload never leaves the machine." },
  { k: "The bundle is the deliverable",
    v: "<code>inference.py</code>, <code>preprocessing.json</code>, the fitted artifact, pinned "
       + "requirements, checksums and a reference forecast to check against." },
  { k: "Refusals over plausible numbers",
    v: "Wrong columns, the wrong cadence or too little history stop the forecast rather than being "
       + "filled in from stored medians." },
];

const ICON_TRAIN = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M3 17.5 L9 10.5 L13.5 14 L21 5.5" stroke="currentColor" stroke-width="2"
        stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="9" cy="10.5" r="1.9" fill="currentColor"/>
  <circle cx="13.5" cy="14" r="1.9" fill="currentColor"/>
  <path d="M3 21h18" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity=".35"/>
</svg>`;

const ICON_PREDICT = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M3 15 L8 11 L11.5 13.5" stroke="currentColor" stroke-width="2"
        stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M11.5 13.5 L16 7.5 L21 4.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"
        stroke-linejoin="round" stroke-dasharray="3 3"/>
  <path d="M16 7.5 L21 4.5 L21 10" stroke="currentColor" stroke-width="2" stroke-linecap="round"
        stroke-linejoin="round" opacity=".45"/>
  <path d="M3 21h18" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity=".35"/>
</svg>`;

/**
 * The hero's series is not decoration drawn by hand: it is a seasonal
 * trend with a forecast fan, generated by the same arithmetic the app's
 * charts use, so it reads like the product rather than like stock art.
 */
function homeHeroArt() {
  const W = 420, H = 190, n = 96, split = 70, pad = 10;
  const val = (i) => 60 + i * 0.62 + 14 * Math.sin((i / 12) * Math.PI * 2);
  const spread = (i) => (i < split ? 0 : (i - split) * 0.85);
  // Scale to what is actually drawn, band included. Hard-coding the
  // domain let the interval run off the top of the frame.
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    lo = Math.min(lo, val(i) - spread(i));
    hi = Math.max(hi, val(i) + spread(i));
  }
  const x = (i) => pad + (i / (n - 1)) * (W - 2 * pad);
  const y = (v) => (H - 16) - ((v - lo) / (hi - lo)) * (H - 16 - pad);
  const histPts = [], fcPts = [], bandHi = [], bandLo = [];
  for (let i = 0; i < n; i++) {
    if (i <= split) histPts.push(`${x(i).toFixed(1)},${y(val(i)).toFixed(1)}`);
    if (i >= split) {
      fcPts.push(`${x(i).toFixed(1)},${y(val(i)).toFixed(1)}`);
      bandHi.push(`${x(i).toFixed(1)},${y(val(i) + spread(i)).toFixed(1)}`);
      bandLo.push(`${x(i).toFixed(1)},${y(val(i) - spread(i)).toFixed(1)}`);
    }
  }
  return `
  <figure class="home-art-frame">
    <svg class="home-art" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img"
         aria-label="a seasonal series with a forecast and a widening 95% interval past the origin">
      <polygon class="home-art-band" points="${bandHi.join(" ")} ${bandLo.reverse().join(" ")}"/>
      <line class="home-art-origin" x1="${x(split).toFixed(1)}" y1="${pad - 4}" x2="${x(split).toFixed(1)}" y2="${H - 16}"/>
      <polyline class="home-art-hist" points="${histPts.join(" ")}"/>
      <polyline class="home-art-fc" points="${fcPts.join(" ")}"/>
      <line class="home-art-axis" x1="0" y1="${H - 14}" x2="${W}" y2="${H - 14}"/>
    </svg>
    <figcaption>
      <span class="key hist">history</span>
      <span class="key fc">forecast</span>
      <span class="key band">95% interval</span>
      <span class="spacer"></span>
      <span class="origin-note">origin</span>
    </figcaption>
  </figure>`;
}

/**
 * Predict is three screens, not one scroll.
 *
 * It used to stack model choice, the upload and its two gates, the run
 * controls and the forecast on a single screen: by the time a forecast
 * came back the chart was a page and a half below the table you started
 * from, and the column check for a file you had already replaced was
 * still sitting in the middle of it. Each step now owns a screen, with
 * the same shape as the wizard -- one decision, then forward.
 *
 *   40  pick a saved model
 *   41  give it a file (columns and history are checked here)
 *   42  run it and read the forecast
 *
 * Forward is gated on the previous step's state, so screen 42 cannot be
 * reached with a file the column gate refused.
 */
const PREDICT_STEPS = [
  { screen: 40, n: 1, label: "Saved model" },
  { screen: 41, n: 2, label: "New data" },
  { screen: 42, n: 3, label: "Forecast" },
  // Layer L6: order quantities from each saved model's latest forecast.
  // Always reachable: it reads saved forecasts, not this session's upload.
  { screen: 43, n: 4, label: "Plan orders" },
  // Layer L7: agents or lines per interval from a saved model's forecast.
  { screen: 44, n: 5, label: "Staffing" },
];

function predictReach(screen) {
  if (screen === 41) return !!state.predictModelId;
  if (screen === 42) return !!(state.predictUpload && state.predictUpload.check.ok);
  return true;
}

function predictSteps(current) {
  return "";  // the top bar's sub-tabs replace this strip
  // eslint-disable-next-line no-unreachable
  return `<div class="predict-steps">
    ${PREDICT_STEPS.map((st) => {
      const done = st.screen < current && predictReach(st.screen);
      const reachable = predictReach(st.screen);
      return `<button class="predict-step${st.screen === current ? " current" : ""}${done ? " done" : ""}"
                      data-action="predict-goto" data-screen="${st.screen}" ${reachable ? "" : "disabled"}>
                <span class="n">${st.n}</span>${esc(st.label)}
              </button>`;
    }).join('<span class="predict-step-sep">→</span>')}
  </div>`;
}

function predictModelLine(m) {
  if (!m) return "";
  return `<div class="mono-note">${esc(m.model || "")} · ${esc(m.variant || "")} · ${esc(m.config || "")}
    · target <b>${esc(m.target_column || "—")}</b> · ${esc(m.frequency || "")} · h=${esc(String(m.horizon ?? "—"))}
    ${m.min_history_rows ? `· needs ≥ ${esc(String(m.min_history_rows))} periods` : ""}</div>`;
}

/** 40 — which saved model. */
function renderPredictModels() {
  const models = state.savedModels;
  if (models === null) {
    return `${pageHead({ title: "Pick a saved model" })}<div class="panel"><span class="spinner-line">loading saved models…</span></div>`;
  }
  const picked = models.find((m) => m.id === state.predictModelId) || null;

  const modelRows = models.length
    ? models.map((m) => `
        <tr class="${m.id === state.predictModelId ? "row-picked" : ""}">
          <td><span class="pill small ${m.id === state.predictModelId ? "dark" : ""}"
                    data-action="predict-pick" data-id="${esc(m.id)}">${m.id === state.predictModelId ? "selected" : "select"}</span></td>
          <td><b>${esc(m.name)}</b>${versionTag(m)}<div class="mono-note">${esc(m.model || "")} · ${esc(m.variant || "")} · ${esc(m.config || "")}</div></td>
          <td class="mono-note">${esc(m.target_column || "—")}</td>
          <td class="mono-note">${esc(m.frequency || "—")} · h=${esc(String(m.horizon ?? "—"))}</td>
          <td class="mono-note">${historyNeedCell(m)}</td>
          <td class="mono-note">${esc((m.created_utc || "").replace("T", " ").replace("Z", ""))}</td>
          <td class="mono-note">${esc(m.source_filename || "—")}</td>
          <td>
            <a class="pill small ghost" href="/api/models/${esc(m.id)}/bundle" download>zip</a>
            <span class="pill small ghost" data-action="predict-delete" data-id="${esc(m.id)}">delete</span>
          </td>
        </tr>`).join("")
    : `<tr><td colspan="8" class="mono-note">No saved models yet. Train one first — step 35 saves it under a name.</td></tr>`;

  const ens = models.filter((m) => m.model === "Ensemble").length;
  return `
    ${pageHead({ title: "Pick a saved model",
      lede: "Each saved model carries its own preprocessing, so the file it wants is the file it was trained on.",
      actions: `<span class="pill ghost" data-action="predict-refresh">Refresh</span>` })}
    ${kpiStrip([
      { label: "Saved models", value: fmtNum(models.length), sub: `${ens} ensemble${ens === 1 ? "" : "s"} · ${models.length - ens} single` },
      picked ? { label: "Selected", html: `<span style="font-size:18px">${esc(picked.name)}</span>`, sub: `${esc(picked.model || "")} · ${esc(picked.frequency || "")}` } : null,
    ])}
    ${state.savedModelsError ? `<div class="banner error">${esc(state.savedModelsError)}</div>` : ""}
    ${panel("Saved models", `<div class="elig-table-wrap tw">
        <table class="elig-table fit-table">
          <thead><tr><th></th><th>Name</th><th>Target</th><th>Cadence</th>
            <th title="periods of history the bundle demands before it will forecast">History</th>
            <th>Saved</th><th>Trained from</th><th></th></tr></thead>
          <tbody>${modelRows}</tbody>
        </table>
      </div>`, { flush: true })}
    ${pageFoot(`<button class="pill ghost" data-action="go-home">← Start</button>`,
      `<button class="pill dark" data-action="predict-goto" data-screen="41" ${picked ? "" : "disabled"}>
          ${picked ? `Next: new data for ${esc(picked.name)} →` : "Next: new data →"}
        </button>`)}`;
}

/** 41 — the file, and the two gates it has to pass. */
function renderPredictData() {
  const picked = (state.savedModels || []).find((m) => m.id === state.predictModelId) || null;
  if (!picked) return renderPredictModels();
  const up = state.predictUpload;
  const ready = !!(up && up.check.ok);

  const side = panel("Checked before anything runs", `<ul class="checks">
      ${checkItem(up ? (up.check.ok ? "done" : "bad") : "todo", "Columns", "match the training file")}
      ${checkItem(up && up.dates ? (up.dates.ok === false ? "bad" : "done") : "todo", "Dates", "on the cadence this model was trained on")}
      ${checkItem(up && up.history ? (up.history.ok === false ? "bad" : "done") : "todo", "History", "as long as its features reach back")}
    </ul>`);
  return `
    ${pageHead({ title: `New data for ${picked.name}`,
      lede: "Upload the latest history. The bundle refuses rather than guesses: wrong columns, a different cadence or too little history stop the forecast.",
      meta: predictModelLine(picked) })}
    ${withSide(panel(up ? "File" : "", `
      ${up ? `
        <div class="file-box">
          <div class="row">
            <span class="file-name">${esc(up.filename)}</span>
            <span class="file-size">${esc(up.size_label)}</span>
          </div>
          <div class="pill-row"><span class="pill ghost" data-action="predict-replace">Replace file</span></div>
        </div>
        ${renderColumnCheck(up.check)}
        ${renderDateCheck(up.dates)}
        ${renderHistoryCheck(up.history)}
      ` : `
        <div class="dropzone" id="predictDrop">
          drag the new file here &nbsp;·&nbsp; or <u>browse</u>
          <div class="hint">csv · tsv · xls · xlsx · json · parquet — same columns as <code>${esc(picked.source_filename || "the training file")}</code></div>
        </div>
        <input type="file" id="predictFile" style="display:none" accept=".csv,.tsv,.txt,.xls,.xlsx,.json,.parquet">
      `}
      ${state.predictBusy && !up ? `<div class="spinner-line">reading file…</div>` : ""}
      ${state.predictError && !up ? `<div class="banner error" style="margin-top:10px">${esc(state.predictError)}</div>` : ""}`), side)}
    ${pageFoot(`<button class="pill ghost" data-action="predict-goto" data-screen="40">← Saved model</button>`,
      `<button class="pill dark" data-action="predict-goto" data-screen="42" ${ready ? "" : "disabled"}>Next: forecast →</button>`)}`;
}

/** 42 — run it, and read what came back. */
/** The level pills, and what rolling up to each one would mean. */
function renderRollupControl(model) {
  const native = model.frequency;
  const levels = rollupLevelsFor(native);
  if (levels.length < 2) {
    return `<div class="mono-note" style="margin-top:8px">This model is ${esc(native || "?")}, the
      coarsest cadence there is — nothing to roll up to.</div>`;
  }
  const current = levels.includes(state.predictRollup) ? state.predictRollup : native;
  const how = model.aggregation || "sum";
  const verb = AGG_VERB[how] || "summed";
  // Weeks do not divide months: a week can start in March and end in
  // April. Rolling weekly data to a calendar level is an assignment, not
  // a partition, and the screen says which end of the week decides.
  const straddles = native === "weekly" && current !== "weekly";
  return `
    <div class="pill-row" style="margin-top:10px">
      <span class="mono-note">Read as</span>
      ${levels.map((lv) => `<span class="pill small ${lv === current ? "dark" : ""}"
          data-action="predict-rollup" data-level="${esc(lv)}">${esc(ROLLUP_LABELS[lv])}${
            lv === native ? " (model)" : ""}</span>`).join("")}
    </div>
    <div class="mono-note" style="margin-top:4px">
      ${current === native
        ? `The cadence this model forecasts at. Coarser levels above roll these periods up; finer is not
           offered, because a ${esc(native)} model holds no information below ${esc(native)} and splitting
           its numbers would invent a shape it never estimated. Press ${esc(ROLLUP_LABELS[native])} again
           at any point to come back down to it.`
        : `${esc(ROLLUP_LABELS[current])} figures, ${esc(verb)} from the ${esc(native)} series — this
           model's own duplicate-timestamp rule${model.aggregation ? "" : " (assumed: sum, the rule was not recorded)"},
           so the roll-up matches how the series was built. Observed history and forecast are rolled up
           together, so a bucket that spans the forecast origin is a real total for that ${esc(ROLLUP_LABELS[current].replace(/ly$/, ""))};
           the table says how much of each is which. The 95% interval is not drawn up here:
           quantiles do not add, and the two honest ways to combine them (assume independent errors, or
           assume the worst) disagree by more than the band is worth.${
             straddles ? " Weeks do not divide calendar periods evenly; each week is assigned to the"
               + " period its Monday falls in." : ""}`}
    </div>`;
}

/** The chart and the table, at whichever level is selected. */
function renderForecastAt(res, model) {
  const native = model.frequency;
  const levels = rollupLevelsFor(native);
  const level = levels.includes(state.predictRollup) ? state.predictRollup : native;
  const how = model.aggregation || "sum";
  const tail = (res.history_tail || []).slice(-state.predictHistoryPoints);

  if (level === native) {
    return `${renderForecastChart(res.rows, model.target_column || "", tail)}
      <div class="elig-table-wrap" style="margin-top:10px">
        <table class="elig-table fit-table">
          <thead><tr><th>DATE</th><th>FORECAST</th><th>LOWER 95</th><th>UPPER 95</th></tr></thead>
          <tbody>${res.rows.map((r) => `
            <tr><td class="mono-note">${esc(r.date)}</td>
                <td><b>${r.forecast === null ? "—" : esc(String(r.forecast))}</b></td>
                <td class="mono-note">${r.lower === null ? "—" : esc(String(r.lower))}</td>
                <td class="mono-note">${r.upper === null ? "—" : esc(String(r.upper))}</td></tr>`).join("")}
          </tbody>
        </table>
      </div>`;
  }

  // History and forecast are rolled up as ONE series. Rolling them
  // separately made the bucket the forecast starts in -- usually a quarter
  // holding two observed months and one forecast one -- read as a quarter
  // total of a single month, which is the number nobody wants. Where a
  // native date appears in both, the forecast's value wins: in `frozen`
  // mode the model re-forecasts periods that have since been observed.
  const fcDates = new Set(res.rows.map((r) => r.date));
  const merged = [
    ...tail.filter((h) => !fcDates.has(h.date)).map((h) => ({ date: h.date, value: h.value, kind: "actual" })),
    ...res.rows.map((r) => ({ date: r.date, value: r.forecast, kind: "forecast" })),
  ];
  const buckets = rollUp(merged, level, how, native);
  if (!buckets.length) {
    return `<div class="banner warn" style="margin-top:10px">Nothing to roll up at this level.</div>`;
  }

  const fcBuckets = buckets.filter((b) => b.nForecast > 0);
  const histBuckets = buckets.filter((b) => b.nForecast === 0);
  const chart = renderForecastChart(
    fcBuckets.map((b) => ({ date: b.date, forecast: b.value, lower: null, upper: null })),
    model.target_column || "",
    histBuckets.map((b) => ({ date: b.date, value: b.value })),
    {
      xFormat: (s) => s,
      unit: ROLLUP_LABELS[level].replace(/ly$/, ""),
      histLabel: `observed (${histBuckets.length})`,
      fcLabel: "contains forecast",
      sub: `${fcBuckets.length} ${ROLLUP_LABELS[level].replace(/ly$/, "")}${fcBuckets.length === 1 ? "" : "s"}`
        + ` containing forecast, rolled up from ${res.rows.length} ${esc(native)}`
        + ` period${res.rows.length === 1 ? "" : "s"}`,
    },
  );
  const anyPartial = buckets.some((b) => b.partial);
  const anyMixed = buckets.some((b) => b.nActual > 0 && b.nForecast > 0);
  const headName = ROLLUP_LABELS[level].replace(/ly$/, "").toUpperCase();
  const valueHead = how === "sum" ? "TOTAL" : how.toUpperCase();
  return `${chart}
    ${anyPartial ? `<div class="banner warn" style="margin-top:8px">A bucket marked <b>partial</b> holds
      only some of its ${esc(native)} periods — the series shown does not cover it end to end, so its
      ${esc(how === "sum" ? "total" : how)} is not comparable with a full one. Only the first and last
      bucket can be partial; the ones between are complete.</div>` : ""}
    ${anyMixed ? `<div class="banner" style="margin-top:8px">A bucket marked <b>mixed</b> is part observed
      and part forecast — that is what a forecast that starts mid-${esc(ROLLUP_LABELS[level].replace(/ly$/, ""))}
      rolls up to.</div>` : ""}
    <div class="elig-table-wrap" style="margin-top:10px">
      <table class="elig-table fit-table">
        <thead><tr><th>${esc(headName)}</th>
          <th>${esc(valueHead)}</th>
          <th>${esc(String(native).toUpperCase())} PERIODS</th>
          <th>MADE OF</th><th></th></tr></thead>
        <tbody>${buckets.map((b) => `
          <tr><td class="mono-note">${esc(b.date)}</td>
              <td><b>${esc(fmtNum(b.value))}</b></td>
              <td class="mono-note">${b.n}</td>
              <td class="mono-note">${b.nActual && b.nForecast
                  ? `mixed — ${b.nActual} observed + ${b.nForecast} forecast`
                  : b.nForecast ? "forecast" : "observed"}</td>
              <td class="mono-note">${b.partial ? "partial" : ""}</td></tr>`).join("")}
        </tbody>
      </table>
    </div>`;
}

/**
 * Layer L3 on the Forecast screen: an ensemble's weights moving as actuals
 * come back. Shown for ensembles only. Each run scores the forecasts this
 * model issued earlier against the actuals in the uploaded file, then
 * proposes (or, in auto, applies) new weights.
 */
function renderOnlinePanel(picked) {
  if (!picked || picked.model !== "Ensemble") return "";
  const st = state.onlineState[picked.id];
  if (!st) {
    if (state.onlineLoading !== picked.id) loadOnline(picked.id);
    return `<div class="card" style="margin-top:14px"><div class="subtle">Loading re-weighting…</div></div>`;
  }
  if (!st.available) return "";
  const pct = (v) => `${Math.round((v || 0) * 100)}%`;
  const keys = Object.keys(st.weights || {});
  const short = (k) => k.replace("::", " · ");
  const colors = ["#2a78d6", "#1baf7a", "#eda100", "#9cc3f0", "#eb6834", "#8a6fd1"];
  const history = (st.events || []).filter((e) => ["start", "applied", "proposed"].includes(e.event)).slice(-12);
  const bars = history.map((e, i) => `
    <div class="ow-bar${e.event === "proposed" ? " proposed" : ""}" title="${esc(e.event)} · ${esc(e.at || "")}">
      ${keys.map((k, j) => `<span style="height:${Math.round((e.weights[k] || 0) * 100)}%;background:${colors[j % colors.length]}"></span>`).join("")}
    </div>`).join("");
  const modeBtn = (m, label) => `<button class="pill${st.mode === m ? " dark" : " ghost"}" data-action="online-mode"
      data-mode="${m}" data-model="${esc(picked.id)}" aria-pressed="${st.mode === m}" ${state.busy ? "disabled" : ""}>${label}</button>`;
  const p = st.pending;
  const log = (st.events || []).slice(-8).reverse().map((e) => `
    <tr><td class="mono-note">${esc((e.at || "").replace("T", " ").replace("Z", ""))}</td>
        <td>${esc(e.event)}</td>
        <td class="mono-note">${e.n_points ? `${e.n_points} actuals` : "—"}</td>
        <td class="mono-note">${esc(e.note || (e.event === "start" ? "weights from step 30.5" : ""))}</td></tr>`).join("");
  return `
    <div class="card" style="margin-top:14px">
      <div class="title-row">
        <div>
          <h3 style="margin:0">Re-weighting after deploy <span class="mono-note">(layer L3)</span></h3>
          <div class="mono-note">Each run scores this model's earlier forecasts against the actuals in your file, then moves weight toward the members that were right recently.
            Rule: Hedge η ${st.eta} · floor ${pct(st.floor)} · max ±${pct(st.max_step)} per update · ${st.forecasts_issued} forecasts issued · ${st.points_scored} actuals scored.</div>
        </div>
        <div class="pill-row" role="group" aria-label="Re-weighting mode">
          ${modeBtn("off", "Off")}${modeBtn("propose", "Propose, I confirm")}${modeBtn("auto", "Apply automatically")}
        </div>
      </div>
      ${p ? `
      <div class="banner warn" style="margin-top:10px">
        <b>New weights proposed</b> from ${p.n_points} returned actuals: ${keys.map((k) => `${esc(short(k))} ${pct((p.previous || st.weights)[k])} → ${pct(p.weights[k])}`).join(" · ")}.
        Nothing changes until you choose.
        <div class="pill-row" style="margin-top:8px">
          <button class="pill dark" data-action="online-decide" data-decision="apply" data-model="${esc(picked.id)}" ${state.busy ? "disabled" : ""}>Apply new weights</button>
          <button class="pill ghost" data-action="online-decide" data-decision="keep" data-model="${esc(picked.id)}" ${state.busy ? "disabled" : ""}>Keep current weights</button>
        </div>
      </div>` : ""}
      ${st.retrain_hint ? `<div class="banner warn" style="margin-top:10px">${esc(st.retrain_hint)}</div>` : ""}
      <div class="ow-chart" aria-label="Weights over time">${bars}</div>
      <div class="pill-row" style="margin-top:6px">
        ${keys.map((k, j) => `<span class="mono-note"><span class="ow-swatch" style="background:${colors[j % colors.length]}"></span>${esc(short(k))} ${pct(st.weights[k])}</span>`).join("")}
        ${p ? `<span class="mono-note">· dashed bar = proposal</span>` : ""}
      </div>
      ${log ? `<div class="elig-table-wrap" style="margin-top:10px"><table class="elig-table">
        <thead><tr><th>When (UTC)</th><th>Event</th><th>Points</th><th>Biggest move</th></tr></thead><tbody>${log}</tbody></table></div>` : ""}
    </div>`;
}

async function loadOnline(modelId) {
  state.onlineLoading = modelId;
  try {
    state.onlineState[modelId] = await api(`/api/models/${modelId}/online`);
  } catch (err) {
    state.onlineState[modelId] = { available: false };
  } finally {
    state.onlineLoading = null;
    render();
  }
}

async function updateOnline(modelId, body) {
  state.busy = true;
  render();
  try {
    state.onlineState[modelId] = await api(`/api/models/${modelId}/online`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch (err) {
    state.predictError = err.message;
  } finally {
    state.busy = false;
    render();
  }
}

// ------------------------------------------------- Plan orders (layer L6)
async function loadPlan() {
  try {
    const data = await api("/api/plan");
    const prev = state.plan || {};
    state.plan = {
      defaults: data.defaults, models: data.models, ruleColumns: data.rule_columns,
      settings: prev.settings || { ...data.defaults },
      items: prev.items || {},
      include: prev.include || new Set(data.models.filter((m) => m.has_forecast).map((m) => m.id)),
      rules: prev.rules || null, result: null, error: null,
    };
    await recomputePlan();
  } catch (err) {
    state.fatalError = err.message;
    render();
  }
}

// ------------------------------------------------- Staffing (layer L7)
const STAFF_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

async function loadStaffing() {
  try {
    const opts = await api("/api/staffing");
    const prev = state.staffing || {};
    const withFc = opts.saved_models.filter((m) => m.has_forecast);
    const workload = prev.workload || "calls";
    state.staffing = {
      options: opts,
      modelId: prev.modelId && opts.saved_models.some((m) => m.id === prev.modelId) ? prev.modelId : (withFc[0] || {}).id || null,
      workload, model: prev.model || "auto",
      interval: prev.interval || opts.defaults.interval, quantile: prev.quantile || opts.defaults.quantile,
      settings: prev.settings || staffDefaults(opts, workload),
      open: prev.open || opts.defaults.open, close: prev.close || opts.defaults.close,
      days: prev.days || new Set(opts.defaults.days), split: prev.split || "flat", profile: prev.profile || null,
      result: null, error: null,
    };
    await recomputeStaffing();
  } catch (err) {
    state.fatalError = err.message;
    render();
  }
}

/** The settings a workload starts from: the shared defaults, then its own. */
function staffDefaults(opts, workload) {
  const d = opts.defaults, w = opts.workloads[workload];
  return {
    aht: w.aht, answer_within: w.answer_within, patience: w.patience, concurrency: w.concurrency,
    service_level: d.service_level, shrinkage: d.shrinkage, max_occupancy: d.max_occupancy,
    workload_occupancy: d.workload_occupancy, blocking: d.blocking,
  };
}

function staffModelUsed(sf) {
  return sf.model === "auto" ? sf.options.workloads[sf.workload].recommended : sf.model;
}

async function recomputeStaffing() {
  const sf = state.staffing;
  if (!sf) return;
  if (!sf.modelId) { sf.result = null; render(); return; }
  const m = staffModelUsed(sf);
  const settings = { ...sf.settings };
  // Workload on phone lines has no response window: each interval stands alone.
  if (m === "W" && sf.workload === "lines") settings.answer_within = 0;
  try {
    sf.result = await api("/api/staffing", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: sf.modelId, workload: sf.workload, model: sf.model, interval: sf.interval,
        quantile: sf.quantile, settings, open: sf.open, close: sf.close, days: [...sf.days].sort(),
        split: sf.split, profile_csv: sf.profile ? sf.profile.text : null,
      }),
    });
    sf.error = null;
  } catch (err) {
    sf.result = null;
    sf.error = err.message;
  }
  render();
}

/** The inputs that mean something for this workload and model, with the
 *  unit each is typed in (the API takes seconds and fractions). */
function staffFields(sf) {
  const m = staffModelUsed(sf), wl = sf.workload;
  const long = wl === "emails";
  const time = (key, label, help) => long
    ? { key, label: `${label} (hours)`, scale: 3600, help }
    : { key, label: `${label} (seconds)`, scale: 1, help };
  const f = [{ key: "aht", label: wl === "lines" ? "Average call length (seconds)" : "Average handle time (seconds)", scale: 1,
               help: wl === "chats" ? "per chat" : "talk + after-contact work" }];
  if (wl === "chats") f.push({ key: "concurrency", label: "Concurrent chats per agent", scale: 1, step: 1, help: "slots each agent works at once" });
  if (m === "A" || m === "C") {
    f.push({ key: "service_level", label: "Service level target (%)", scale: 0.01, help: "share answered within the time below" });
    f.push(time("answer_within", "Answer within", ""));
  }
  if (m === "A") f.push(time("patience", "Average patience", "how long before people give up"));
  if (m === "B") f.push({ key: "blocking", label: "Blocking target (%)", scale: 0.01, help: "share turned away when all are busy" });
  if (m === "W") {
    if (wl !== "lines") f.push(long ? time("answer_within", "Response target", "cleared within")
                                    : { key: "answer_within", label: "Response target (minutes)", scale: 60, help: "cleared within" });
    f.push({ key: "workload_occupancy", label: "Max occupancy (%)", scale: 0.01, help: "deferred work runs hotter" });
  }
  if (wl !== "lines") {
    f.push({ key: "shrinkage", label: "Shrinkage (%)", scale: 0.01, help: "breaks, training, absence" });
    if (m !== "W") f.push({ key: "max_occupancy", label: "Max occupancy (%)", scale: 0.01, help: "cap on time busy" });
  }
  return f;
}

function renderStaffing() {
  const sf = state.staffing;
  if (!sf) return `${pageHead({ title: "Staffing" })}<div class="panel"><span class="spinner-line">Loading saved forecasts…</span></div>`;
  const o = sf.options, W = o.workloads[sf.workload], m = staffModelUsed(sf), res = sf.result;
  const pct = (v, dp = 1) => (v == null ? "—" : `${(v * 100).toFixed(dp)}%`);
  const dur = (v) => (v == null ? "—" : v >= 3600 ? `${(v / 3600).toFixed(1)} h` : v >= 60 ? `${(v / 60).toFixed(1)} min` : `${v.toFixed(0)} s`);
  const models = o.saved_models;
  const lines = sf.workload === "lines";
  const noun = lines ? "lines" : "agents";
  const SUBS = { calls: "phone calls answered live", chats: "live chat; several at once per agent",
                 emails: "emails, tickets, cases", lines: "phone lines or trunks to size" };
  const MSUBS = { A: "waits in a queue; some give up", C: "waits in a queue; nobody gives up",
                  B: "no queue; turned away when full", W: "backlog cleared within a target" };
  // One option card; `action`/`value` go to the same handlers as the chips.
  const card = (action, value, title, sub, on, tag = "") => `
    <button type="button" class="opt${on ? " on" : ""}" data-action="${action}" data-value="${esc(String(value))}" aria-pressed="${on}">
      <span class="opt-radio" aria-hidden="true"></span>
      <span><span class="opt-title">${esc(title)}${tag}</span>${sub ? `<span class="opt-sub">${sub}</span>` : ""}</span>
    </button>`;
  const fields = staffFields(sf).map((f) => {
    const v = sf.settings[f.key];
    const shown = v == null ? "" : +(v / f.scale).toFixed(4);
    return `<label class="staff-field"><span class="staff-label">${esc(f.label)}</span>
      <input type="number" step="${f.step || "any"}" min="0" value="${esc(String(shown))}" data-action="staff-setting" data-key="${f.key}" data-scale="${f.scale}">
      ${f.help ? `<span class="sub">${esc(f.help)}</span>` : ""}</label>`;
  }).join("");
  const step = res && res.split_info ? res.split_info.forecast_step_minutes : null;
  const splitting = step != null && step > sf.interval && sf.interval !== 1440;
  const stepWord = step === 1440 ? "daily" : step === 60 ? "hourly" : `every ${step} min`;

  const setup = `
    ${panel("1 · What is the workload?", `<div class="opts">${Object.entries(o.workloads).map(([k, v]) =>
        card("staff-workload", k, v.label, `${esc(SUBS[k] || "")}<br><span class="tag">recommended: ${esc(o.models[v.recommended])}</span>`, sf.workload === k)).join("")}</div>`)}
    ${panel("2 · How finely do you staff?", `<div class="opts">${o.intervals.map((iv) =>
        card("staff-interval", iv, iv === 1440 ? "Daily" : `${iv} min`, iv === 1440 ? "totals for the day" : `${Math.round(((Number(sf.close.slice(0, 2)) * 60 + Number(sf.close.slice(3, 5))) - (Number(sf.open.slice(0, 2)) * 60 + Number(sf.open.slice(3, 5)))) / iv)} intervals a day`, sf.interval === iv)).join("")}</div>
      ${splitting ? `<div class="note-box" style="margin-top:12px">The forecast is ${stepWord}, so each period is split into ${sf.interval}-min intervals inside opening hours:</div>
        <div class="opts" style="margin-top:10px">
          ${card("staff-split", "flat", "Flat over opening hours", "equal share per interval", sf.split === "flat")}
          ${card("staff-split", "profile", "By an uploaded profile", "CSV: weekday (optional), time, share", sf.split === "profile")}
        </div>
        ${sf.split === "profile" ? `<label class="pill ghost small" style="cursor:pointer;margin-top:10px">${sf.profile ? esc(sf.profile.name) : "Upload profile CSV"}
          <input type="file" accept=".csv,text/csv" data-action="staff-profile" style="display:none"></label>` : ""}` : ""}`)}
    ${panel("3 · Which model?", `<div class="opts">
        ${card("staff-mmodel", "auto", `Auto · ${o.models[W.recommended]}`, "the recommended model for this workload", sf.model === "auto")}
        ${Object.entries(o.models).map(([k, v]) => card("staff-mmodel", k, v, MSUBS[k],
          sf.model === k, k === W.recommended ? ` <span class="tag">recommended</span>` : "")).join("")}
      </div>
      <div class="note-box${o.fit_notes[sf.workload][m] ? " warn" : ""}" style="margin-top:12px">${o.fit_notes[sf.workload][m]
        ? `${esc(o.models[m])} on ${esc(W.label.toLowerCase())}: ${esc(o.fit_notes[sf.workload][m])}`
        : `${esc(o.models[m])} is the natural fit for ${esc(W.label.toLowerCase())}.`}</div>`, { extra: "any model works with any workload" })}
    ${panel("4 · Targets and inputs", `<div class="staff-fields">${fields}</div>`)}
    ${panel("5 · Opening hours and forecast", `<div class="staff-fields">
        <label class="staff-field"><span class="staff-label">Opens</span><input type="time" value="${esc(sf.open)}" data-action="staff-hours" data-key="open"></label>
        <label class="staff-field"><span class="staff-label">Closes</span><input type="time" value="${esc(sf.close === "24:00" ? "23:59" : sf.close)}" data-action="staff-hours" data-key="close"></label>
        <div class="staff-field"><span class="staff-label">Open on</span>
          <div class="staff-days">${STAFF_DAYS.map((d, i) => `<label><input type="checkbox" data-action="staff-day" data-value="${i}" ${sf.days.has(i) ? "checked" : ""}> ${d}</label>`).join("")}</div></div>
      </div>
      <div class="opts" style="margin-top:14px">
        ${card("staff-quantile", "P50", "P50", "the median — short about half the time", sf.quantile === "P50")}
        ${card("staff-quantile", "P80", "P80", "covers about 4 days in 5", sf.quantile === "P80", ` <span class="tag">recommended</span>`)}
        ${card("staff-quantile", "P90", "P90", "covers 9 days in 10 · costs more", sf.quantile === "P90")}
      </div>`)}`;

  const s = res ? res.summary : null;
  const quality = !s ? null
    : m === "A" ? { label: "Expected abandon", value: pct(s.abandon), sub: `service level ${pct(s.service_level)}` }
    : m === "C" ? { label: "Expected service level", value: pct(s.service_level), sub: `average wait ${dur(s.asa)}` }
    : m === "B" ? { label: "Worst blocking", value: pct(s.max_blocking, 2), sub: `target ${pct(sf.settings.blocking, 1)}` }
    : { label: "Average occupancy", value: pct(s.occupancy), sub: `cap ${pct(sf.settings.workload_occupancy, 0)}` };
  const cols = ["Interval", `Forecast ${W.unit} (${sf.quantile})`, lines ? "Lines" : "Agents"]
    .concat(lines ? [] : ["Scheduled"])
    .concat(m === "A" || m === "C" ? ["Service level", "Avg wait"] : [])
    .concat(m === "A" ? ["Abandon"] : []).concat(m === "B" ? ["Blocking"] : []).concat(["Occupancy"]);
  const maxAgents = res ? Math.max(1, ...res.intervals.map((r) => r.agents)) : 1;
  const sameDay = res && res.intervals.length && res.intervals.every((r) => r.start.slice(0, 10) === res.intervals[0].start.slice(0, 10));
  const rows = res ? res.intervals.map((r) => `<tr>
      <td class="mono-note">${esc(sameDay ? r.start.slice(11) : r.start)}–${esc(r.end.slice(11))}</td>
      <td class="num">${r.volume.toFixed(r.volume < 20 ? 1 : 0)}</td>
      <td class="num"><span class="staff-bar"><i style="width:${(100 * r.agents / maxAgents).toFixed(0)}%"></i></span><b>${r.agents}</b></td>
      ${lines ? "" : `<td class="num">${r.scheduled}</td>`}
      ${m === "A" || m === "C" ? `<td class="num">${pct(r.service_level)}</td><td class="num">${dur(r.asa)}</td>` : ""}
      ${m === "A" ? `<td class="num">${pct(r.abandon)}</td>` : ""}${m === "B" ? `<td class="num">${pct(r.blocking, 2)}</td>` : ""}
      <td class="num${r.occupancy > 0.88 ? " warn-note" : ""}">${pct(r.occupancy)}</td></tr>`).join("") : "";
  const results = res ? `
    ${kpiStrip([
      { label: `Peak ${noun}`, value: String(s.peak_agents), sub: esc(s.peak_at) },
      { label: lines ? "Line-hours" : "Agent-hours", value: s.agent_hours.toFixed(0), sub: `${s.volume.toFixed(0)} ${esc(W.unit)} in opening hours` },
      lines ? null : { label: "Scheduled at peak", value: String(s.peak_scheduled), sub: `after ${pct(sf.settings.shrinkage, 0)} shrinkage` },
      quality,
    ])}
    ${res.notes.filter((n) => n !== res.fit_note).map((n) => `<div class="banner">${esc(n)}</div>`).join("")}
    ${panel(`Staffing plan · ${res.model_label} · ${res.quantile}`, `<div class="tw" style="max-height:560px;overflow-y:auto"><table class="staff-table">
        <thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
      <div class="sub panel-pad">Service level counts every contact offered: one that gives up before the threshold was not answered within it. Within an interval arrivals are taken as steady, which is why the interval matters.</div>`,
      { flush: true, extra: `<span>${res.intervals.length} interval${res.intervals.length === 1 ? "" : "s"} · ${esc(res.split_info.how)}${res.calibrated ? " · calibrated band" : ""}</span>` })}` : "";

  const side = `${panel("Your setup", `<ul class="checks">
      ${checkItem("current", esc(W.label), "workload", "1")}
      ${checkItem("current", sf.interval === 1440 ? "Daily" : `${sf.interval} min`, "staffing interval", "2")}
      ${checkItem("current", esc(o.models[m]), m === W.recommended ? "recommended for this workload" : "your choice — see the note under it", "3")}
      ${checkItem("current", esc(sf.quantile), "forecast staffed to", "4")}
    </ul>`)}
    <div class="note-box">Erlang A is solved exactly as a queue where people give up; Erlang B and C use their standard formulas. Nothing is forecast again here.</div>`;
  const picker = `<label>Forecast <select data-action="staff-model-id" aria-label="Saved model">
      ${models.length ? models.map((x) => `<option value="${esc(x.id)}" ${x.id === sf.modelId ? "selected" : ""} ${x.has_forecast ? "" : "disabled"}>${esc(x.name)}${x.has_forecast ? ` · ${x.periods} periods` : " · no forecast yet"}</option>`).join("")
        : `<option>No saved models yet</option>`}</select></label>`;
  return `
    ${pageHead({ title: "Staffing",
      lede: "Turn a saved forecast into the people or lines needed in each interval. Pick the workload and how finely you staff; the model and its inputs follow, and any model can be chosen for any workload.",
      actions: picker })}
    ${sf.error ? `<div class="banner error">${esc(sf.error)}</div>` : ""}
    ${!models.some((x) => x.has_forecast) ? `<div class="banner warn">No saved model has a forecast yet. Save one at step 35, then run it on the Forecast step.</div>` : ""}
    ${withSide(setup, side)}
    ${results}
    ${pageFoot(`<button class="pill ghost" data-action="predict-goto" data-screen="43">← Plan orders</button>`,
      `<button class="pill dark" data-action="staff-download" ${res ? "" : "disabled"}>Download staffing (CSV)</button>`)}`;
}

async function recomputePlan() {
  const pl = state.plan;
  if (!pl) return;
  const items = pl.models.filter((m) => pl.include.has(m.id)).map((m) => ({
    model_id: m.id, ...(pl.items[m.id] || {}),
  }));
  try {
    pl.result = await api("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ settings: pl.settings, items, rules_csv: pl.rules ? pl.rules.text : null }),
    });
    pl.error = null;
  } catch (err) {
    pl.error = err.message;
  }
  render();
}

function renderPlan() {
  const pl = state.plan;
  if (!pl) return `${pageHead({ title: "Order plan" })}<div class="panel"><span class="spinner-line">Loading saved forecasts…</span></div>`;
  const st = pl.settings;
  const res = pl.result;
  const cr = res ? res.critical_ratio : null;
  const byId = Object.fromEntries(((res && res.rows) || []).map((r) => [r.model_id, r]));
  const num = (v, dp = 0) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(dp));
  const field = (key, label, step = "any", hint = "") => `
    <label class="plan-field">${label}
      <input type="number" step="${step}" min="0" value="${esc(st[key] == null ? "" : String(st[key]))}"
             ${key === "budget" || key === "capacity" ? 'placeholder="no limit"' : ""} data-action="plan-setting" data-key="${key}">
      ${hint ? `<span class="mono-note">${hint}</span>` : ""}</label>`;
  const limitsOn = st.budget != null || st.capacity != null;
  const rows = pl.models.map((m) => {
    const on = pl.include.has(m.id);
    const it = pl.items[m.id] || {};
    const r = byId[m.id];
    const cell = (k) => `<input type="number" min="0" step="any" class="plan-cell" value="${esc(String(it[k] ?? ""))}"
        placeholder="${k.startsWith("unit_") ? "1" : "0"}" data-action="plan-item" data-id="${esc(m.id)}" data-key="${k}" aria-label="${k.replace("_", " ")} for ${esc(m.name)}" ${on ? "" : "disabled"}>`;
    const result = !on ? `<td colspan="5" class="mono-note">not in this plan</td>`
      : !m.has_forecast ? `<td colspan="5" class="mono-note">no forecast yet — run it on the Forecast step</td>`
      : !r ? `<td colspan="5" class="mono-note">…</td>`
      : r.error ? `<td colspan="5" class="mono-note bad">${esc(r.error)}</td>`
      : `<td>${num(r.demand_p50)}</td><td>${num(r.target_stock)}</td>
         <td class="plan-order">${num(r.order)}${r.order_unconstrained != null && r.order_unconstrained !== r.order
            ? `<br><span class="mono-note">was ${num(r.order_unconstrained)}</span>` : ""}</td>
         <td>${Math.round(r.in_stock_probability * 100)}%</td>
         <td class="mono-note">${esc(r.why)}${r.from_rules ? ` · rules file sets stock on hand + on order to ${num(r.position)}` : ""}${r.calibrated ? "" : " · uncalibrated band"}</td>`;
    return `<tr${on ? "" : ' class="ens-off"'}>
      <td><input type="checkbox" class="elig-checkbox" data-action="plan-include" data-id="${esc(m.id)}" ${on ? "checked" : ""}
                 aria-label="Include ${esc(m.name)}" ${m.has_forecast ? "" : "disabled"}></td>
      <td><b>${esc(m.name)}</b><br><span class="mono-note">${esc(m.target_column || "")}${m.origin ? ` · forecast from ${esc(m.origin)}` : ""}${m.has_forecast ? ` · ${m.horizon} periods` : ""}</span></td>
      <td>${cell("on_hand")}</td><td>${cell("on_order")}</td>
      ${limitsOn ? `<td>${cell("unit_cost")}</td><td>${cell("unit_volume")}</td>` : ""}${result}</tr>`;
  }).join("");
  const inputs = `
      <div class="plan-settings stack">
        ${field("stockout_cost", "Stockout cost per unit")}
        ${field("holding_cost", "Holding cost per unit")}
        ${field("cover_periods", "Periods an order must cover", "1", "lead time + review period")}
        ${field("moq", "Minimum order", "1")}
        ${field("pack_size", "Pack size", "1")}
        ${field("error_correlation", "Error correlation across periods", "0.1", "0 = independent · 1 = move together")}
        ${field("budget", "Purchase budget (shared)", "any", "Σ unit cost × order · blank = none")}
        ${field("capacity", "Capacity (shared)", "any", "Σ unit volume × order · blank = none")}
      </div>
      <div class="pill-row" style="margin-top:14px">
        <label class="pill ghost" style="cursor:pointer">Upload rules CSV
          <input type="file" accept=".csv,text/csv" data-action="plan-rules" style="display:none"></label>
        ${pl.rules ? `<button class="pill ghost" data-action="plan-rules-clear">Remove</button>` : ""}
      </div>
      <div class="sub" style="margin-top:6px">${pl.rules ? `${esc(pl.rules.name)} — overrides typed values for the models it names`
        : `optional · columns: model, ${esc((pl.ruleColumns || []).join(", "))}`}</div>`;
  const limitBars = res && res.limits ? Object.entries(res.limits).map(([name, u]) => {
    const pct = u.limit ? Math.min(100, Math.round(100 * u.used / u.limit)) : 0;
    return `<div class="limit">
        <div class="limit-head"><span>${esc(name)}</span><span class="num">${num(u.used)} of ${num(u.limit)}</span></div>
        <div class="track"><div class="fill${u.binding ? " warn" : ""}" style="width:${pct}%"></div></div>
        <div class="sub">${u.binding ? `binding — the plan wanted ${num(u.wanted)}` : "not binding"}</div>
      </div>`;
  }).join("") + (res.cost_of_limits > 0 ? `<div class="sub">The limits add ${num(res.cost_of_limits, 2)} to expected stockout + holding cost.</div>` : "") : "";
  const used = pl.models.filter((m) => pl.include.has(m.id)).length;
  const main = `
    ${kpiStrip([
      { label: "Total to order", value: res ? num(res.total_order) : "—", sub: "units" },
      { label: "Service target", value: cr != null ? `P${Math.round(cr * 100)}` : "—", sub: cr != null ? `in stock ${Math.round(cr * 100)}% of the time` : "set the two costs" },
      { label: "Expected cost", value: res ? num(res.total_expected_cost, 2) : "—", sub: "shortage + holding" },
      { label: "Models in plan", value: `${used} / ${pl.models.length}` },
    ])}
    ${pl.error ? `<div class="banner error">${esc(pl.error)}</div>` : ""}
    ${res && res.problems && res.problems.length ? `<div class="banner warn">${res.problems.map((p) => `<div>${esc(p)}</div>`).join("")}</div>` : ""}
    ${limitBars ? panel("Limits", `<div class="limits">${limitBars}</div>`) : ""}
    ${panel("Orders", `<div class="elig-table-wrap tw"><table class="elig-table">
        <thead><tr><th>Use</th><th>Model</th><th>On hand</th><th>On order</th>
          ${limitsOn ? "<th>Unit cost</th><th>Unit volume</th>" : ""}<th>Demand P50 over cover</th>
          <th>Target stock</th><th>Order</th><th>In stock</th><th>Why</th></tr></thead>
        <tbody>${rows || `<tr><td colspan="9" class="mono-note">No saved models yet — save one at step 35.</td></tr>`}</tbody>
      </table></div>`, { flush: true })}
    <div class="sub">Demand over the cover period sums the forecast; its spread comes from the calibrated P10–P90 (layer L5) when the model has it, otherwise from the model's own band, marked "uncalibrated". Expected costs assume normal demand.</div>`;
  return `
    ${pageHead({ title: "Order plan",
      lede: "Turn each saved model's latest forecast and its uncertainty into an order quantity. Set the costs and any shared limits; the plan balances running out against over-stocking. Nothing is forecast again here." })}
    <div class="layout plan-layout">
      <aside class="layout-side plan-inputs">${panel("Inputs", inputs)}</aside>
      <div class="layout-main">${main}</div>
    </div>
    ${pageFoot(`<button class="pill ghost" data-action="predict-goto" data-screen="42">← Forecast</button>`,
      `<button class="pill dark" data-action="plan-download" ${res && res.rows && res.rows.length ? "" : "disabled"}>Download plan (CSV)</button>`)}`;
}

function renderPredictRun() {
  const picked = (state.savedModels || []).find((m) => m.id === state.predictModelId) || null;
  const up = state.predictUpload;
  if (!picked || !up || !up.check.ok) return renderPredictData();
  const res = state.predictResult;

  const resultBlock = !res ? "" : panel("Forecast", `
      ${(res.warnings || []).map((w) => `<div class="banner warn" style="margin-bottom:8px">${esc(w)}</div>`).join("")}
      ${renderRollupControl(picked)}
      ${renderForecastAt(res, picked)}`,
    { extra: `<span>${esc(res.summary || "")}</span><button class="pill dark small" data-action="predict-download">Download CSV</button>` });

  const controls = `
      <div class="pill-row">
        <label class="field-inline">Mode
          <select data-action="predict-mode">
            ${["continue", "frozen", "refit"].map((mo) =>
              `<option value="${mo}" ${state.predictMode === mo ? "selected" : ""}>${mo}</option>`).join("")}
          </select>
        </label>
        <label class="field-inline">Horizon
          <input type="number" min="1" placeholder="${esc(String(picked.horizon ?? ""))}"
                 value="${esc(state.predictHorizon)}" data-action="predict-horizon" style="width:80px">
        </label>
        <label class="field-inline" title="how many observed periods the chart draws before the origin">History
          <input type="range" min="${HISTORY_POINTS_MIN}" max="${HISTORY_POINTS_MAX}" step="1"
                 value="${state.predictHistoryPoints}" data-action="predict-history-points"
                 ${state.predictTailBusy ? "disabled" : ""} style="width:120px">
          <span class="mono-note">${state.predictHistoryPoints}${state.predictTailBusy ? " …" : ""}</span>
        </label>
        <button class="pill dark" data-action="predict-run" ${state.predictBusy ? "disabled" : ""}>
          ${state.predictBusy ? "forecasting…" : res ? "Run again →" : "Run forecast →"}
        </button>
      </div>
      <div class="sub" style="margin-top:10px">
        <b>continue</b> forecasts from the last row of the uploaded file. <b>frozen</b> holds the original
        training origin and reproduces the bundled reference forecast — use it to check the bundle works.
        <b>refit</b> re-estimates the model's own parameters on the new history, keeping every preprocessing
        statistic fixed. Leaving horizon blank uses the validated ${esc(String(picked.horizon ?? "?"))};
        anything beyond it is unverified.
      </div>
      ${state.predictError ? `<div class="banner error" style="margin-top:10px">${esc(state.predictError)}
        ${state.predictHint ? `<div style="margin-top:6px">${esc(state.predictHint)}</div>` : ""}</div>` : ""}`;

  return `
    ${pageHead({ title: `Forecast with ${picked.name}`,
      lede: "Runs the saved bundle's own inference.py — the same script that is in the zip. Nothing is refitted; every median, clip bound and scaler comes from the stored preprocessing.",
      meta: `<div class="page-meta">from <b>${esc(up.filename)}</b> — ${esc(up.history && up.history.rows !== null ? String(up.history.rows) + " rows" : "checked")}, columns accepted</div>` })}
    ${renderOnlinePanel(picked)}
    ${res ? kpiStrip([
      { label: "Periods forecast", value: fmtNum(res.rows.length) },
      { label: "Run time", value: `${esc(String(res.seconds ?? "—"))} s` },
      { label: "Mode", value: state.predictMode || "continue" },
    ]) : ""}
    ${panel("Run", controls)}
    ${resultBlock}
    ${pageFoot(`<button class="pill ghost" data-action="predict-goto" data-screen="41">← New data</button>`,
      `<button class="pill" data-action="predict-goto" data-screen="43">Plan orders →</button>`)}`;
}


/** Esc closes an open series dialog. Registered once, on the document,
 *  rather than per render -- re-binding it every paint would stack one
 *  listener per render for the life of the session. */
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  // Ask the DOM, not a list of state keys. The list version missed every
  // dialog added after it was written, and a dialog Esc cannot close is a
  // trap that also jams the page behind it.
  if (!screenEl.querySelector(".modal-scrim")) return;
  closeSeriesModal();
});

function bindEvents() {
  attachChartHover(screenEl);
  screenEl.querySelectorAll("[data-action]").forEach((el) => {
    const action = el.dataset.action;
    const evt = el.tagName === "SELECT" || el.tagName === "INPUT" ? "change" : "click";
    el.addEventListener(evt, (e) => handleAction(action, el, e));
    // A name typed but not blurred would otherwise be lost when the save
    // pill re-renders the row.
    if (el.tagName === "INPUT" && (action === "save-name" || action === "predict-horizon"
                                   || action.startsWith("project-draft-") || action.startsWith("project-edit-"))) {
      el.addEventListener("input", (e) => handleAction(action, el, e));
    }
  });

  const pdz = document.getElementById("predictDrop");
  const pfi = document.getElementById("predictFile");
  if (pdz && pfi) {
    pdz.addEventListener("click", () => pfi.click());
    pfi.addEventListener("change", () => { if (pfi.files[0]) uploadForPrediction(pfi.files[0]); });
    ["dragover", "dragenter"].forEach((ev) =>
      pdz.addEventListener(ev, (e) => { e.preventDefault(); pdz.classList.add("drag-over"); }));
    ["dragleave", "drop"].forEach((ev) =>
      pdz.addEventListener(ev, (e) => { e.preventDefault(); pdz.classList.remove("drag-over"); }));
    pdz.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files[0];
      if (file) uploadForPrediction(file);
    });
  }

  const dz = document.getElementById("dropzone");
  const fi = document.getElementById("fileInput");
  if (dz && fi) {
    dz.addEventListener("click", () => fi.click());
    fi.addEventListener("change", () => {
      if (fi.files[0]) uploadFile(fi.files[0]);
    });
    ["dragover", "dragenter"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("drag-over");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("drag-over");
      })
    );
    dz.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files[0];
      if (file) uploadFile(file);
    });
  }
}

function handleAction(action, el, e) {
  switch (action) {
    case "toggle-theme":
      applyTheme(state.theme === "dark" ? "light" : "dark");
      render();
      break;
    case "go-home":
      state.screen = 0;
      if (state.savedModels === null) loadSavedModels();
      render();
      break;
    case "home-train":
      // Training starts from a project: pick one, or make one. A run
      // already in progress is still reachable from the rail.
      state.screen = 50;
      loadProjects();
      render();
      break;
    case "home-predict":
      state.screen = 40;
      if (state.savedModels === null) loadSavedModels();
      render();
      break;
    case "goto-predict":
      state.screen = 40;  // always the first predict step, never mid-flow
      state.saveNotice = null;
      state.saveError = null;
      if (state.savedModels === null) loadSavedModels();
      render();
      break;
    case "predict-refresh":
      state.savedModels = null;
      render();
      loadSavedModels();
      break;
    case "save-name":
      state.saveNames[el.dataset.key] = el.value;
      break;
    case "goto-projects":
      state.screen = 50;
      loadProjects();
      render();
      break;
    case "project-draft-name":
      state.projectDraft.name = el.value;
      break;
    case "project-draft-desc":
      state.projectDraft.description = el.value;
      break;
    case "project-create":
      createProject();
      break;
    case "project-open":
      openProject(el.dataset.id);
      break;
    case "project-new-run":
      startProjectRun();
      break;
    case "project-scratch-run":
      // Training without a project: nothing is written to disk, as before.
      freshWizard(null);
      render();
      break;
    case "run-resume":
      resumeRun(el.dataset.id);
      break;
    case "run-delete":
      deleteRun(el.dataset.id, el.dataset.name);
      break;
    case "project-delete":
      deleteProject();
      break;
    case "project-edit":
      state.projectEdit = { name: state.project.name, description: state.project.description || "" };
      render();
      break;
    case "project-edit-name":
      state.projectEdit.name = el.value;
      break;
    case "project-edit-desc":
      state.projectEdit.description = el.value;
      break;
    case "project-edit-save":
      saveProjectEdit();
      break;
    case "project-edit-cancel":
      state.projectEdit = null;
      render();
      break;
    case "save-model":
      saveNamedModel(el.dataset.key);
      break;
    case "save-pooled-model":
      savePooledModel(el.dataset.series, el.dataset.key);
      break;
    case "predict-goto": {
      const target = Number(el.dataset.screen);
      // Forward only where the previous step's gate has actually passed --
      // screen 42 with a file the column check refused would run nothing.
      if (!predictReach(target)) break;
      if (state.savedModels === null) loadSavedModels();
      state.screen = target;
      render();
      if (target === 43) loadPlan();
      if (target === 44) loadStaffing();
      break;
    }
    case "predict-pick":
      state.predictModelId = el.dataset.id;
      state.predictUpload = null;
      state.predictResult = null;
      state.predictError = null;
      state.predictHint = "";
  state.predictHint = "";
      state.predictHorizon = "";
      render();
      break;
    case "predict-delete":
      deleteSavedModel(el.dataset.id);
      break;
    case "predict-replace":
      state.predictUpload = null;
      state.predictResult = null;
      state.predictError = null;
      state.predictHint = "";
  state.predictHint = "";
      render();
      break;
    case "predict-mode":
      state.predictMode = el.value;
      render();
      break;
    case "predict-horizon":
      state.predictHorizon = el.value;
      break;
    case "predict-rollup":
      state.predictRollup = el.dataset.level;
      render();
      break;
    case "predict-history-points": {
      const n = Math.max(HISTORY_POINTS_MIN, Math.min(HISTORY_POINTS_MAX, Number(el.value) || 8));
      if (n === state.predictHistoryPoints) break;
      state.predictHistoryPoints = n;
      const have = ((state.predictResult || {}).history_tail || []).length;
      if (state.predictResult && have < n) refreshHistoryTail();
      else render();
      break;
    }
    case "predict-run":
      runPrediction();
      break;
    case "predict-download":
      downloadForecastCsv();
      break;
    case "dismiss-render-error":
      state.renderError = null;
      render();
      break;
    case "dismiss-error":
      state.fatalError = null;
      render();
      break;
    case "resume-poll":
      resumePolling();
      break;
    case "goto-step":
      enterScreen(Number(el.dataset.screen));
      break;
    case "goto-screen": {
      // Backwards only. Jumping forward would skip the decisions the later
      // screens are built from, and every one of them is a real input.
      const target = Number(el.dataset.screen);
      const pos = pipelinePos(target);
      if (pos === -1 || pos <= (state.maxPos || 0)) enterScreen(target);
      break;
    }
    case "replace-file":
      state.fileId = null;
      state.format = null;
      render();
      break;
    case "next-1":
      state.screen = 2;
      render();
      break;
    case "back-to-1":
      state.screen = 1;
      render();
      break;
    case "back-to-2":
      state.screen = 2;
      state.parseError = null;
      render();
      break;
    case "back-to-3":
      state.screen = 3;
      render();
      break;
    case "back-to-4":
      state.screen = 4;
      render();
      break;
    case "back-to-5":
      state.screen = 5;
      render();
      break;
    case "back-to-7":
      state.screen = 7;
      render();
      break;
    case "back-to-8":
      state.screen = 8;
      render();
      break;
    case "back-to-9":
      state.screen = 9;
      render();
      break;
    case "back-to-10":
      state.screen = 10;
      render();
      break;
    case "back-to-11":
      state.screen = 11;
      render();
      break;
    case "back-to-12":
      state.screen = 12;
      render();
      break;
    case "back-to-13":
      enterScreen(13);
      break;
    case "back-to-15":
      enterScreen(15);
      break;
    case "back-to-16":
      state.screen = 16;
      render();
      break;
    case "read-file":
      doParse();
      break;
    case "header-dec":
      state.settings.header_row = Math.max(0, state.settings.header_row - 1);
      render();
      break;
    case "header-inc":
      state.settings.header_row = state.settings.header_row + 1;
      render();
      break;
    case "set-header":
      state.settings.header_row = Number(el.dataset.row);
      render();
      break;
    case "next-3":
      loadRoles();
      break;
    case "pick-another":
      resetAll();
      break;
    case "set-role":
      setColumnRole(el.dataset.col, el.value);
      render();
      break;
    case "confirm":
      doConfirm();
      break;
    case "dtype-kind":
      setDtypeDecision(el.dataset.col, el.value);
      break;
    case "agg-override":
      setAggOverride(el.dataset.col, el.value);
      break;
    case "freq-override":
      setFreqOverride(el.value);
      break;
    case "toggle-truncate":
      toggleTruncate();
      break;
    case "apply-cleaning":
      applyCleaning();
      break;
    case "profile-series":
      changeProfileSeries(el.value);
      break;
    case "drill-in":
      toggleDrillIn(el.dataset.col);
      break;
    case "next-missingness":
      // Arrive on the scope step 10 was showing, rather than silently
      // widening back to the whole file between two adjacent screens.
      loadProfileMissingness(
        (state.profileColumnsScope && state.profileColumnsScope.series_key) || null);
      break;
    case "missingness-series":
      changeMissingnessSeries(el.value);
      break;
    case "profile-decision":
      setProfileDecision(el.dataset.col, el.dataset.decision);
      break;
    case "record-continue":
      recordProfileDecisions();
      break;
    case "start-over":
      resetAll();
      break;
    case "next-split":
      goToSplit();
      break;
    case "split-horizon-dec":
      adjustSplitHorizon(-1);
      break;
    case "split-horizon-inc":
      adjustSplitHorizon(1);
      break;
    case "lock-split":
      lockSplit();
      break;
    case "provenance-decision":
      setProvenanceDecisionAndApply(el.dataset.key, el.dataset.decision);
      break;
    case "provenance-all":
      setProvenanceForUndecided(el.dataset.decision);
      break;
    case "apply-provenance":
      applyProvenanceSemantics();
      break;
    case "split-horizon-unit":
      setSplitHorizonUnit(el.value);
      break;
    case "split-window-size":
      setSplitWindowSize(el.dataset.key, el.value);
      break;
    case "imputation-strategy":
      setImputationStrategy(el.dataset.series, el.dataset.column, el.dataset.strategy);
      break;
    case "transform-mode":
      setTransformMode(el.dataset.mode);
      break;
    case "features-evaluation":
      updateFeaturesConfig({ evaluation_mode: el.dataset.mode });
      break;
    case "outlier-treatment":
      setOutlierTreatment(el.dataset.series, el.dataset.column, el.dataset.date, el.dataset.treatment);
      break;
    case "outlier-toggle-column":
      toggleOutlierColumn(el.dataset.column);
      break;
    case "outlier-toggle-point":
      toggleOutlierPoint(el.dataset.column, el.dataset.date);
      break;
    case "outlier-bulk-treatment":
      setOutlierBulkTreatment(el.dataset.column, el.dataset.treatment);
      break;
    case "de-series":
      changeDeSeries(el.value);
      break;
    case "series-open":
      toggleSeriesRow(el.dataset.series);
      break;
    case "modal-close":
      closeSeriesModal();
      break;
    case "modal-scrim":
      // Only a click on the scrim ITSELF closes; one that started inside
      // the dialog and ended on the backdrop (a drag over a table) must
      // not throw the screen away.
      if (e && e.target === el) closeSeriesModal();
      break;
    case "column-report-open":
      toggleColumnReportRow(el.dataset.series);
      break;
    case "eligibility-open":
      toggleEligibilityRowOpen(el.dataset.series);
      break;
    case "pooled-ship":
      state.pooledShip = { ...(state.pooledShip || {}), [el.dataset.key]: el.dataset.value };
      render();
      break;
    case "pooled-search-toggle":
      togglePooledSearch(el.dataset.key);
      break;
    case "pooled-bundles-open":
      togglePooledBundles(el.dataset.key);
      break;
    case "features-pooled-open":
      // `renderSeriesTable` keys its control on `data-series`, whatever the
      // row actually is -- here a booster.
      state.featuresPooledOpen = state.featuresPooledOpen === el.dataset.series
        ? null : el.dataset.series;
      render();
      break;
    case "features-open":
      toggleFeaturesRowOpen(el.dataset.series);
      break;
    case "gate-open":
      togglePhaseGRow(el.dataset.series, null);
      break;
    case "refit-open":
      togglePhaseGRow(el.dataset.series, adoptStoredRefit);
      break;
    case "bundles-open":
      togglePhaseGRow(el.dataset.series, async (k) => {
        if (await adoptStoredRefit(k)) await loadBundleManifest();
      });
      break;
    case "missingness-open":
      toggleMissingnessRow(el.dataset.series);
      break;
    case "finish-phase-e":
      finishPhaseE();
      break;
    case "layer-toggle":
      toggleLayer(el.dataset.id);
      break;
    case "layer-level": {
      const l = (state.layers || []).find((x) => x.id === "hierarchy");
      const cur = new Set((l && l.settings && l.settings.levels) || []);
      if (cur.has(el.dataset.key)) cur.delete(el.dataset.key); else cur.add(el.dataset.key);
      setHierarchyLevels((state.layerGroupKeys || []).filter((k) => cur.has(k)));
      break;
    }
    case "hierarchy-run":
      runHierarchy();
      break;
    case "hierarchy-forward":
      loadHierarchyForward();
      break;
    case "hierarchy-download":
      if (state.hierarchy && state.hierarchy.forward) {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([state.hierarchy.forward.csv], { type: "text/csv" }));
        a.download = "reconciled_forecast.csv";
        a.click();
        URL.revokeObjectURL(a.href);
      }
      break;
    case "ens-toggle": {
      const row = (state.fitResult?.rows || []).find((r) => r.model === "Ensemble");
      const cur = new Set(row?.ensemble?.members || []);
      if (cur.has(el.dataset.key)) cur.delete(el.dataset.key); else cur.add(el.dataset.key);
      setEnsembleMembers([...cur]);
      break;
    }
    case "ens-auto":
      setEnsembleMembers(null);
      break;
    case "plan-setting":
      if (state.plan) {
        const k = el.dataset.key;
        const blankIsNone = k === "budget" || k === "capacity";
        state.plan.settings[k] = el.value === "" ? (blankIsNone ? null : 0) : Number(el.value);
        recomputePlan();
      }
      break;
    case "plan-item":
      if (state.plan) {
        const it = state.plan.items[el.dataset.id] || (state.plan.items[el.dataset.id] = {});
        it[el.dataset.key] = el.value === "" ? null : Number(el.value);
        recomputePlan();
      }
      break;
    case "plan-include":
      if (state.plan) {
        if (state.plan.include.has(el.dataset.id)) state.plan.include.delete(el.dataset.id);
        else state.plan.include.add(el.dataset.id);
        recomputePlan();
      }
      break;
    case "plan-rules":
      if (state.plan && el.files && el.files[0]) {
        const file = el.files[0];
        file.text().then((text) => { state.plan.rules = { name: file.name, text }; recomputePlan(); });
      }
      break;
    case "plan-rules-clear":
      if (state.plan) { state.plan.rules = null; recomputePlan(); }
      break;
    case "plan-download":
      if (state.plan && state.plan.result) {
        const blob = new Blob([state.plan.result.csv], { type: "text/csv" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "order_plan.csv";
        a.click();
        URL.revokeObjectURL(a.href);
      }
      break;
    case "staff-model-id":
      if (state.staffing) { state.staffing.modelId = el.value; recomputeStaffing(); }
      break;
    case "staff-workload":
      if (state.staffing && state.staffing.workload !== el.dataset.value) {
        const sf = state.staffing;
        sf.workload = el.dataset.value;
        sf.model = "auto";
        // handle time, targets and concurrency belong to the workload
        sf.settings = { ...sf.settings, ...Object.fromEntries(Object.entries(staffDefaults(sf.options, sf.workload))
          .filter(([k]) => ["aht", "answer_within", "patience", "concurrency"].includes(k))) };
        recomputeStaffing();
      }
      break;
    case "staff-mmodel":
      if (state.staffing) { state.staffing.model = el.dataset.value; recomputeStaffing(); }
      break;
    case "staff-interval":
      if (state.staffing) { state.staffing.interval = Number(el.dataset.value); recomputeStaffing(); }
      break;
    case "staff-quantile":
      if (state.staffing) { state.staffing.quantile = el.dataset.value; recomputeStaffing(); }
      break;
    case "staff-split":
      if (state.staffing) { state.staffing.split = el.dataset.value; recomputeStaffing(); }
      break;
    case "staff-profile":
      if (state.staffing && el.files && el.files[0]) {
        const file = el.files[0];
        file.text().then((text) => { state.staffing.profile = { name: file.name, text }; recomputeStaffing(); });
      }
      break;
    case "staff-setting":
      if (state.staffing && el.value !== "") {
        state.staffing.settings[el.dataset.key] = Number(el.value) * Number(el.dataset.scale || 1);
        recomputeStaffing();
      }
      break;
    case "staff-hours":
      if (state.staffing && el.value) { state.staffing[el.dataset.key] = el.value; recomputeStaffing(); }
      break;
    case "staff-day":
      if (state.staffing) {
        const d = Number(el.dataset.value);
        if (state.staffing.days.has(d)) state.staffing.days.delete(d); else state.staffing.days.add(d);
        recomputeStaffing();
      }
      break;
    case "staff-download":
      if (state.staffing && state.staffing.result) {
        const blob = new Blob([state.staffing.result.csv], { type: "text/csv" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "staffing_plan.csv";
        a.click();
        URL.revokeObjectURL(a.href);
      }
      break;
    case "online-mode":
      updateOnline(el.dataset.model, { mode: el.dataset.mode });
      break;
    case "online-decide":
      updateOnline(el.dataset.model, { decision: el.dataset.decision });
      break;
    case "ens-method":
      updateEnsemble({ method: el.dataset.method === "auto" ? null : el.dataset.method });
      break;
    case "layers-continue":
      continueFromLayers();
      break;
    case "elig-toggle-row":
      toggleEligibilityRow(el.dataset.id);
      break;
    case "elig-select-all":
      setEligibilitySelectionAll(true);
      break;
    case "elig-select-none":
      setEligibilitySelectionAll(false);
      break;
    case "elig-toggle-series":
      toggleSeriesInRun(el.dataset.series);
      break;
    case "pooled-estimator":
      togglePooledEstimator(el.dataset.value);
      break;
    case "pooled-series":
      togglePooledSeries(el.dataset.key);
      break;
    case "fit-series-tune":
      toggleSeriesTune(el.dataset.series);
      break;
    case "tuned-series-open":
      toggleTunedSeriesRow(el.dataset.series);
      break;
    case "tune-back-to-fit":
      // The untuned comparison is what the tuned one is measured against,
      // so 28-30 stays reachable rather than being left behind.
      state.screen = 16;
      render();
      break;
    case "panel-tune-open": {
      const v = String(el.dataset.series || "").slice(POOLED_ROW.length);
      state.openPanelTune = state.openPanelTune === POOLED_ROW + v ? null : POOLED_ROW + v;
      render();
      break;
    }
    case "pooled-open":
      togglePooledOpen(String(el.dataset.series || "").slice(POOLED_ROW.length));
      break;
    case "pooled-series-expand":
      togglePooledSeriesOpen(el.dataset.key);
      break;
    case "pooled-model-folds":
      togglePooledModelFolds(el.dataset.series, el.dataset.key);
      break;
    case "pooled-untick-mode":
      savePooledConfig({ untick_mode: el.dataset.value });
      break;
    case "pooled-nested-tune":
      togglePooledNestedPick(el.dataset.series, el.dataset.key, "tune");
      break;
    case "pooled-nested-carry":
      togglePooledNestedPick(el.dataset.series, el.dataset.key, "carry");
      break;
    case "elig-toggle-config":
      toggleEligibilityConfig();
      break;
    case "elig-detrending-mode":
      updateEligibilityConfig({ detrending_mode: el.value });
      break;
    case "elig-threshold": {
      const key = el.dataset.key;
      const value = Number(el.value);
      if (Number.isFinite(value)) updateEligibilityConfig({ thresholds: { [key]: value } });
      break;
    }
    case "continue-eligibility":
      continueFromEligibility();
      break;
    case "features-family":
      changeFeaturesFamily(el.dataset.family);
      break;
    case "features-toggle-config":
      toggleFeaturesConfig();
      break;
    case "features-strategy":
      updateFeaturesConfig({ forecast_strategy: el.dataset.strategy });
      break;
    case "features-country":
      updateFeaturesConfig({ country: el.value });
      break;
    case "features-subdiv":
      updateFeaturesConfig({ subdiv: el.value || null });
      break;
    case "features-budget": {
      const budget = Number(el.value);
      if (Number.isFinite(budget) && budget >= 1) updateFeaturesConfig({ feature_budget: budget });
      break;
    }
    case "features-known-ahead": {
      const next = el.dataset.next;
      updateFeaturesConfig({
        known_ahead_overrides: { [el.dataset.column]: next === "auto" ? null : next === "true" },
      });
      break;
    }
    // The same five controls, against the pooled model's own config. The
    // pooled dialog renders them through `act()`, so the only difference
    // between a series' features screen and the pooled one is which
    // object the click lands on.
    case "pooled-features-evaluation":
      updatePooledFeaturesConfig({ evaluation_mode: el.dataset.mode });
      break;
    case "pooled-features-strategy":
      updatePooledFeaturesConfig({ forecast_strategy: el.dataset.strategy });
      break;
    case "pooled-features-country":
      updatePooledFeaturesConfig({ country: el.value });
      break;
    case "pooled-features-subdiv":
      updatePooledFeaturesConfig({ subdiv: el.value || null });
      break;
    case "pooled-features-budget": {
      const pb = Number(el.value);
      if (Number.isFinite(pb) && pb >= 1) updatePooledFeaturesConfig({ feature_budget: pb });
      break;
    }
    case "pooled-features-known-ahead": {
      const nx = el.dataset.next;
      updatePooledFeaturesConfig({
        known_ahead_overrides: { [el.dataset.column]: nx === "auto" ? null : nx === "true" },
      });
      break;
    }
    case "features-continue":
      continueFromFeatures();
      break;
    case "fit-all-start":
      startFitAll();
      break;
    case "tune-all-start":
      startTuneAll();
      break;
    case "view-tuning":
      // A table this series already has, from the batch run. Going
      // through `start-tuning` would re-run the search to arrive at the
      // same place, which on a tuned panel is the most expensive possible
      // way to change screen.
      state.screen = 17;
      render();
      break;
    case "fit-all-pick":
      // A row in the cross-series table is just another way to move the
      // dropdown, so it goes through the same path -- including the
      // loader and the clearing of everything derived from the old
      // series. Picking the series already on screen is a no-op.
      if ((el.dataset.series || "") !== (state.deSeriesKey || "")) changeDeSeries(el.dataset.series);
      break;
    case "fit-series-open":
      toggleFitSeriesRow(el.dataset.series);
      break;
    case "fit-retry-series":
      startFit();
      break;
    case "fit-toggle-select":
      toggleFitSelected(el.dataset.key);
      break;
    case "fit-toggle-carry":
      toggleFitCarry(el.dataset.key);
      break;
    case "fit-toggle-folds":
      toggleFitFolds(el.dataset.key);
      break;
    case "start-tuning":
      startTuning();
      break;
    case "tune-method":
      state.tuneMethod = el.dataset.value;
      render();
      break;
    case "tune-timeout":
      state.tuneTimeout = Number(el.dataset.value);
      render();
      break;
    case "panel-tune-method":
      state.panelTuneMethod = el.dataset.value;
      render();
      break;
    case "panel-tune-timeout":
      state.panelTuneTimeout = Number(el.dataset.value);
      render();
      break;
    case "to-gate":
      state.screen = 18;
      render();
      break;

    case "back-to-16":
      state.screen = 16;
      render();
      break;
    case "back-to-17":
      state.screen = 17;
      render();
      break;
    case "back-to-18":
      state.screen = 18;
      render();
      break;
    case "back-to-19":
      // Step 33 folded into step 18. Anything that still asks to go
      // "back to selection" means the gate screen.
      state.screen = 18;
      render();
      break;
    case "download-toggle":
      toggleDownloadSelected(el.dataset.key);
      break;
    case "gate-include-series":
      toggleInclude("gateInclude", "series", el.dataset.series);
      break;
    case "gate-include-pooled":
      toggleInclude("gateInclude", "pooled", el.dataset.key);
      break;
    case "export-include-series":
      toggleInclude("exportInclude", "series", el.dataset.series);
      break;
    case "export-include-pooled":
      toggleInclude("exportInclude", "pooled", el.dataset.key);
      break;
    case "panel-refit-start":
      startPanelRefit();
      break;
    case "force-enable":
      forceEnableRejected(el.dataset.key);
      break;
    case "fit-continue":
      continueFromFit();
      break;
    case "to-refit":
      startRefit();
      break;
    case "to-export":
      // On a panel the bundles screen is a list of series; each one's
      // manifest is assembled when that row is opened, so there is
      // nothing to load here and nothing to pick a series for.
      if (isPanel()) {
        state.screen = 21;
        if (state.savedModels === null) loadSavedModels();
        render();
      } else {
        loadBundleManifest();
      }
      break;
    case "refit-expand":
      toggleRefitExpanded(el.dataset.key);
      break;
    case "bundle-expand":
      toggleBundleExpanded(el.dataset.key);
      break;
    case "back-to-20":
      state.screen = 20;
      render();
      break;
  }

  if (el.id === "formatOverride") state.settings.format = el.value;
  if (el.id === "setEncoding") state.settings.encoding = el.value;
  if (el.id === "setDelimiter") state.settings.delimiter = el.value === "\\t" ? "\t" : el.value;
  if (el.id === "setSheet") state.settings.sheet_name = el.value;
  if (el.id === "seasonalPeriod") {
    state.seasonalPeriod = Math.max(1, Number(el.value) || 12);
    refreshGate();
  }
  if (el.id === "splitSeasonalPeriod") {
    state.seasonalPeriod = Math.max(1, Number(el.value) || 12);
    loadSplit();
  }
}

applyTheme(storedTheme() || "light");
render();
// The landing screen reports how many saved models there are, so it needs
// them before it can say anything true about the predict route.
loadSavedModels();
