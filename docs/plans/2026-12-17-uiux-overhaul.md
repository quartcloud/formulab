# FormuLab — UI/UX Overhaul Plan (2026-12-17)

**Baseline:** `main` @ `84323b5` · **Branch:** `uiux/overhaul` (pushed to org)
**Trigger:** Chris's UX feedback on the six polish mockups (2026-12-17).
**Method:** TDD per phase (Iron Law), atomic commits, one phase at a time with Chris's checkpoint approval. Lean on the `developing-with-streamlit` skill (reference docs bundled with streamlit 1.68.0).

## Chris's feedback (2026-12-17, verbatim anchors)

- "I like concept 2 and 6 to consolidate workflows into a single page."
- "I don't want to loose the cell coloration for things like the convergence metrics or the correlations."
- "I like the overview being a summary of the setup of the study… what we could have here in cards are hero correlations, interactions, or data related insights that might be helpful at a glance." → Concept 1 mockup rejected as a repeat of the Correlations/Analyze content; Overview must NOT duplicate analysis views.
- "I like concept 3 as well, but I don't want to lose the granularity and control that we have so far." → keep every existing Request-candidates control.
- "add the ability to upload a constraint profile JSON file, and have that stick until it's changed." → new feature, persistent.
- "I don't love the radio button page navigation, I'd like that to be more of edgeless buttons that the page we are on is highlighted with a button outline."
- "we should branch these changes out into a new branch. I'll let you handle the naming scheme."

## Branch naming scheme (assistant's call, per delegation)

- **`uiux/overhaul`** — long-running overhaul branch off `main`. All overhaul phases commit here.
- **`uiux/p0N-<slug>`** — short-lived spike/phase branches ONLY when isolation helps (e.g. P1 nav prototype); merged back with `--no-ff`, then deleted.
- `main` stays shippable throughout; nothing merges to `main` without Chris's per-phase approval. Push target: `org` only (remote policy).

## Phases (ordered)

### P0 — Foundation: branch, theme config, test harness
- `.streamlit/config.toml` from the skill's theme templates (`dense-dashboard.toml` starting point; `theme.md` cheat sheet) — density/padding + chart/dataframe brand colors via config, NEVER injected CSS (design.md rule).
- Test harness: extend `tests/test_webapp.py` (72 tests) — pin the new nav model and page structure as phases change it; AppTest-based render checks.
- Exit: suite green on branch; theme applied; no regressions beyond intended density.

### P1 — Navigation shell (edgeless buttons) — mockup round first ✅ IMPLEMENTED (2026-12-17)
- Chris picked **variant C** (grouped sidebar). Implemented: `NAV_GROUPS` (STUDY/LOOP/ANALYSIS) + `_render_nav()` in webapp.py — edgeless `type="tertiary"` buttons, active page `type="secondary"` (outlined), Material Symbols icons, per-page help tooltips, nav state in `session_state["nav-page"]`; radio widget removed. Live-verified (landing + click-navigation). Tests: `goto()` drives nav via session_state; `nav-btn-<page>` keys + group labels pinned.
- Sketch 2–3 nav variants (Correlations-v2 precedent: mockups are the source of record):
  (a) sidebar stack of borderless buttons, active = outlined; (b) top horizontal nav (st.navigation position="top" / pills); (c) hybrid. Chris picks.
- Implement chosen pattern; active page highlighted with button outline; Material Symbols icon + help per page (multipage-apps.md).
- Keep nav state in session_state (`nav-page` key already exists).
- Exit: Chris approves live nav; nav tests updated; suite green.

### P2 — Analyze consolidation + loop strip (concepts 6 + 2) ✅ IMPLEMENTED (2026-12-17)
- **Shipped:** commits `00b3663` (nav tweaks: left-justified button text via injected CSS, study selector + Archive|Delete hoisted to pane top), `7630f74` (RED), `45e9d14` (GREEN, pushed to org). Nav 12 → 9 items. Four analysis pages → one **Analyze** page with `st.tabs` (content verbatim; tab order Correlations | Response profiles | Pareto front | Sensitivity). Loop strip: `_loop_strip_states()` derives Setup/Seed data/Request candidates/Ingest results/Analyze states from study state (n_runs, n_iterations, n_ingests, convergence stability) + `_render_loop_strip()` badge markdown (`:green-badge[✓]` done, `:blue-badge[i]` current, `:gray-badge[i]` upcoming), rendered above page content app-wide. New `store.StudySummary.n_ingests` + `_bump_ingest_counter()`. Suite: 555 passed. Pixel-QA verified (tabs, strip colors, left-justified nav).
- Correlations + Response profiles + Pareto front + Sensitivity → one **Analyze** page with `st.tabs` (peer views; layouts.md).
- **Preserve all Styler coloration**: correlation cells (cluster palette, significance stars), convergence/status coloration — pixel-verified QA (canvas-grid constraint: body-cell background-color only).
- Loop progress strip (concept 2): Setup → Seed → Request → Ingest → Analyze stepper drawn above page content on every page, driven by study state (n_runs, iterations, stability flag).
- Decision item (Chris): fold Workflow explainer page into Overview, or keep? → **DECIDED 2026-12-17: keep Workflow separate.** Theme: **dense-dashboard confirmed by Chris** (blue primary #1D4ED8, Inter font, compact padding, dual-mode).
- Exit: tabs render with coloration intact; strip visible app-wide; suite green; Chris approves live.

### P3 — Overview rebuild (revised concept 1) — ✅ IMPLEMENTED (2026-12-17)
- Study setup summary cards: predictor/response counts, roles, constraint posture, sparsity budget, seed-data status.
- Hero insight cards: top |ρ| correlation pairs, top ΔR² interaction pairs (+ coherence), data insights (missingness/outliers) — at a glance, NOT a repeat of Analyze tables.
- Reuse viz.py functions (`predictor_response_table`, `interaction_pairs`, `interaction_coherence`) — no new math.
- Exit: Chris approves; suite green.
- **Shipped:** RED `0a35ef7` (4 P3-scoped failures) → GREEN `fdc1eda` (559 passed). Setup cards = 4 `st.metric` (Predictors / Responses / Sparsity / Constraints, role+formula breakdowns in help tooltips); hero cards = 3 columns (Top correlations from `correlation_matrix`, Top interactions ΔR² + coherence from `interaction_pairs`/`interaction_coherence`, Data insights = missingness + Tukey outlier counts via `_tukey_whisker_ends`); empty-study placeholder caption; seed-data status covered by loop strip + status row. Suite 559 passed; live pixel-QA verified.

### P4 — Request flow + constraint profile (revised concept 3) — ✅ IMPLEMENTED (2026-12-17)
- **Found (P1 live check):** the Request page already has a "Constraint profile JSON (optional)" **textarea** — the persistent file upload builds around/alongside it (upload → same validation path as the textarea; persisted copy makes the textarea state stick).
- Keep ALL current controls/granularity (n, seed, exploratory, model, target, …).
- **Constraint profile JSON upload** (`st.file_uploader`): sticks until changed — persist to study dir (`studies/<name>/constraints.json`), applied to every subsequent request; re-upload replaces; explicit clear/reset affordance.
- Concept-3 mechanics where they preserve granularity: form batching (one submit → one rerun), `st.status` fit narration, `st.toast` confirmation.
- Exit: round-trip test (upload → constraints applied to request → persists across rerun/restart); suite green.
- **Shipped:** RED `5417f40` (3 store + 3 webapp P4-scoped failures) → GREEN `968f688` (565 passed). Persistence: `store.constraints_path/save_constraints/load_constraints/clear_constraints` → `studies/<name>/constraints.json`; Request page: batch controls wrapped in `st.form` (Generate → `st.form_submit_button`; sparsity override deliberately OUTSIDE the form — form batching freezes dependent `disabled` state); constraint-profile upload + save/clear + status caption; textarea prefills from saved profile; `_generate`: `st.status` fit narration + completion toast. Suite 565 passed; live browser QA verified (upload → prefill → constrained candidates all ≥ profile min → restart persistence → clear → invalid-JSON error alert).

### P5 — Polish + closeout
- Theme tuning (dense-dashboard vs bi-dashboard templates), icon/badge consistency, sentence-case audit, spacing (design.md).
- Pixel-verified QA pass over every page (established probe workflow).
- PRD.md milestone row, README, docs sweep; merge `uiux/overhaul` → `main`; push org; tag (v0.3.0?) with Chris.
- Exit: Chris's final sign-off.
- **Checks complete (2026-12-17):** sentence-case audit clean (all labels/headers sentence case; group headers STUDY/LOOP/ANALYSIS intentionally caps). Pixel-QA sweep over all 9 pages + 4 Analyze tabs: 0 exceptions, loop strip on every page, correlation coloration intact (pixel-verified), Overview cards render. README sweep: 12-page → 9-page, grouped-nav table, 565-test counts, overhaul plan-doc links. ✅ **Merged to main `588ac59`, tagged v1.0.0 (v1 MVP)** — Chris sign-off 2026-12-17.

## Order rationale

1. **P0–P1 first:** nav is the shell every other change lives in; restructuring page layout twice is wasted work.
2. **P2 before P3:** Overview hero insights reuse the Analyze views' tables/functions — Analyze must exist first.
3. **P4 is movable:** orthogonal to nav; can slot right after P1 if Chris wants the constraint upload sooner.
4. **P5 last:** polish after structure settles.

## Skill leverage map

| Phase | Streamlit skill docs |
|-------|---------------------|
| P0 | theme.md, assets/templates/themes/configs/*.toml |
| P1 | layouts.md, selection-widgets.md, multipage-apps.md |
| P2 | layouts.md (tabs), data-display.md (Styler coloration) |
| P3 | dashboards.md (metric cards — revised per Chris), data-display.md |
| P4 | layouts.md (forms), design.md (status/toast) |
| P5 | design.md, theme.md |

## Deferred (not in this branch)

- ~~Model performance panel (CV R² thresholds, ARD relevance)~~ — ✅ shipped 2026-12-17 as the fifth Analyze tab (RED `38fbd2b`, GREEN `590ffcf`, suite 577): latest CV R² per response + Δ vs previous, green ≥0.8 / yellow 0.5–0.8 / red <0.5 bands, ARD length-scale relevance shares + at-bound flags from the persisted theta audit trail.
- Concepts 4 (URL-bound filter toolbars) and 5 (row drill-down drawer) — not selected by Chris; revisit after the overhaul lands.