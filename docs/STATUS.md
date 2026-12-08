# Status and handoff

Last updated 2026-12-08. Read this first when resuming the project on a new machine or in a new session.

## Where the project stands
- **Phase 0 (scope and licensing): approved** 2026-12-07. Decisions D-001 to D-008 are Accepted.
- **Phase 1 (baseline): code done, results pending.**
  - The pipeline (download → convert → stats → train → evaluate) is in `scripts/`, with 30 pytest tests passing locally.
  - D-009, D-010 and D-011 are **Proposed**; they become Accepted when Phase 1 is approved.
  - No metrics are in the README yet. Run 1 finished but is not reported (see `docs/RUN_LOG.md`).
- **Phases 2–6:** not started. See `docs/PLAN.md`.

## In flight
- **Kaggle run 2, attempt 2:** the Kaggle notebook `notebook7bd8fba324`, **Version 2**, committed with Save & Run All on 2026-12-07 on GPU T4 x2. It was still queued for a GPU at the last check.
  - It runs on Kaggle's side and does not depend on this PC.
  - Check it from the notebook's viewer page (Logs / Output tabs). **Do not open the editor just to look**: that starts a new interactive GPU session that uses quota.
  - When it finishes, download `phase1_results.zip` from the version's Output tab, unzip it at the repo root (it contains `results/`), then verify the metrics against `results/phase1/metrics_val.json` and update the README and `docs/RUN_LOG.md`.
  - If it failed: the notebook stops at the first failing command, so the Logs tab names the broken step.

## Rules this project follows
- Small commits; never invent numbers (every number comes from a committed script's output file); phase-by-phase with a stop for approval; every trade-off in DECISIONS.md in interview-ready language.
- Civil UAV framing only (search and rescue, traffic monitoring, agriculture).
- Never commit data or weights (D-004).

## Rebuilding the local environment after a reinstall
1. Install Git and Python 3.12 (on Windows: `winget install Git.Git` and `winget install Python.Python.3.12`).
2. Clone and set up:
   ```bash
   git clone https://github.com/pescadorpyke-alt/aerial-perception-project.git
   cd aerial-perception-project
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements-dev.txt -e .   # Linux/macOS: .venv/bin/python
   .venv/Scripts/python -m pytest
   ```
3. Optional, for local CPU smoke tests of training/evaluation: install CPU torch (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`) and `ultralytics==8.4.230`.
4. Set the repo's git identity before committing. The existing commits use `pescadorpyke-alt` with an unconfirmed noreply email; if commits don't link to the GitHub profile, use the `ID+username@users.noreply.github.com` address from GitHub → Settings → Emails.

## Open items
- [ ] Phase 1 results from Kaggle run 2, then Phase 1 approval.
- [ ] Confirm the commit email links to the GitHub profile (see step 4 above).
- [ ] Add the AGPL-3.0 `LICENSE` file (D-004). GitHub's "Add file → Create new file → LICENSE" offers the official text.
