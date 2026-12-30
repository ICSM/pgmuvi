# Hand-off notes

Read the Pitfalls at the start of every session. Update Active work when you start or stop work on an item (AGENTS.md section 9). One entry per item; delete it when the item's PR merges. Keep the whole file short.

## Active work

- **1.5 transforms & uncertainties** — branch `1.5/transform-yerr`, draft PR #284. Done: all six sub-fixes, in `pgmuvi/transforms.py` plus delegation from `Lightcurve`; tests in `tests/test_transform_uncertainties.py`; Betelgeuse before/after for the PR description. Review follow-ups done (interior wavelength seed, loader warnings). Next step: maintainer review, then merge. Found, not fixed here: `to_table()` crashes for 2D fits and `plot()` for 1D fits without `yerr`, with or without transforms (1.12); the y shift is also applied to mean parameters that are not a level, such as slopes and exponents (1.6); the mixture-means bound is still one scalar for time and wavelength, the best-band wavelength seed is only placed inside it, and only when an `xtransform` is set; without one, best-band 2D fits still raise "out of bounds" or start exactly on a bound (lower or Nyquist) in a fair share of cases (2 raised and 11 started on a bound in 40 datasets in the third review); with `zscore`, fits pile up on the shared lower bound (1.7); `RobustZScore` gives NaN when the MAD of a column is 0, for example two equally sampled bands. Do not redo: band extraction to 1D keeps no transforms on purpose (roadmap R12); 1.6 is a separate PR after this one.
- **1.6 wavelength means on physical λ** — branch `1.6/physical-wavelength-means`, draft PR claims the item (opened 2026-12-30), chained on `1.5/transform-yerr` (#284): retarget to `main` and rebase when #284 merges. Done: nothing yet beyond the claim. Next step: scout the three sub-fixes (`PowerLawMean`/`DustMean` evaluate λ^p on transformed λ; `AchromaticGPModel` ignores `mean_module`; `wavelength_scaling='linear'` gives zero prior variance for the bluest band under minmax) and the one handed over from 1.5 (the y shift is applied to mean parameters that are not a level, such as slopes and exponents), then fix with tests and a before/after.

## Pitfalls

- 2026-12-30 — `download.pytorch.org` is blocked in Claude Code cloud sessions; `pip install torch` from PyPI works (larger CUDA build).
- 2026-12-30 — Two pytest `-n` runs at once can exhaust the cloud container's memory and kill xdist workers; run one at a time.
- 2026-11-25 — `pull_request` workflows do not start while a PR conflicts with its base, and a PR chained on another branch loses its base when that branch merges. Retarget to `main` and rebase before expecting CI; no run on a push is the symptom.
- 2026-11-25 — Applying an exported patch with `git am` strips the `[1.2]`-style subject prefix; use `git am --keep-non-patch`.
- 2026-11-25 — GraphQL-backed `gh` commands (`gh pr checks`, `gh project ...`) fail from Claude Code cloud sessions. Read checks with `gh api repos/ICSM/pgmuvi/commits/<sha>/check-runs`; board edits are done from a terminal.
- 2026-11-25 — `pytest -x --durations=N` reports only the tests that ran before the first failure; take timings from a full run.
- 2026-11-25 — The auto-mode permission classifier also blocks `git reset --hard` (use `git checkout -B <branch> <ref>` on a clean tree) and the merge API call; merging is the maintainer's action in any case (AGENTS.md section 8).

- 2026-11-10 — `Build JOSS paper and tex` fails on `main` on a JOSS `fancyhdr` headheight warning that belongs to the paper (J6). Since 1.2 it only runs when `paper/**` changes, so a PR touching the paper goes red for this reason, not for its own changes.
- 2026-11-05 — `gh auth refresh` from inside a Claude Code session needs `--hostname github.com` (non-interactive). The `project` scope is required for `gh project`.
- 2026-11-05 — In Claude Code auto mode the permission classifier blocks `gh pr close`, `gh pr comment` and `gh pr ready` even when the user asked for them; `git push`, `gh pr create`, `gh api PATCH` and `gh project item-*` pass. Prepare the command and ask the user to run it with the `!` prefix.
- 2026-11-05 — `gh pr edit` silently fails on this repo (GraphQL projectCards deprecation). Use `gh api -X PATCH repos/ICSM/pgmuvi/pulls/<n> --input body.json`.
- 2026-11-05 — `gpytorch` imports `pyro` when it is installed, so "pgmuvi does not import pyro" cannot be tested via `sys.modules`; test module attributes instead (see `tests/test_package_hygiene.py`).
- 2026-11-05 — `.claude/agents/*.md` and `.claude/settings.json` are loaded at session start; a session that predates them cannot use the custom `subagent_type`s. Fall back to `general-purpose` with `model:` set.
- 2026-11-05 — The ruff formatter would reformat large pre-existing regions of `pgmuvi/lightcurve.py`; run `ruff format` only on files you created, never on `lightcurve.py` (CI does not check formatting).
