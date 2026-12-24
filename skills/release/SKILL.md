---
name: release
description: Release a DLNet version following SemVer - update CHANGELOG, bump the version, let CI/CD merge dev into main automatically and create the vX.Y.Z tag with a GitHub Release.
triggers: release, version, tag, changelog, publish, semver, ship, bump
---
# Release

Full details: `agent.md` §11.2. Work only on `dev`; do not create branches, do not create tags by hand.

1. Every user-visible change already has a line in `CHANGELOG.md` under `[Unreleased]` (if missing, add it first).
2. Choose the version number: before 1.0, adding a feature or changing behaviour = minor, fixing a bug or docs = patch.
2b. `README.md` and the `doc/` documents are updated for the changes (`agent.md` §17 rule 0); `python scripts/gen_docs.py --check` and `python scripts/release.py docs` pass.
3. Run `python scripts/release.py bump X.Y.Z` (edits every place that records the version, opens the CHANGELOG section, the docs version, regenerates `doc/cli.md`, `doc/zoo.md`). One commit `release: vX.Y.Z` containing: `[Unreleased]` renamed to `[X.Y.Z] - YYYY-MM-DD` with a new empty `[Unreleased]` section; `version` in `pyproject.toml`; `__version__` in `dlnet/__init__.py`; the footer links of `CHANGELOG.md`.
3b. `bump` also writes the skeleton `docs/releases/vX.Y.Z.md` (what changed = the CHANGELOG section; write the upgrade notes and what was NOT verified, replacing every TODO; `release.py check` fails until you do). The release workflow publishes that file as the GitHub Release body (`release.py body X.Y.Z`). Keep `docs/releases/unreleased.md` as the running draft.
4. `python scripts/release.py check && ruff check . && ruff format --check . && python3 -m pytest -q -m "not e2e"`.
5. `git push origin dev` (see the `git-dev-main` skill). The push only runs CI. The agent that owns `main` then runs `promote.yml` by hand (`gh workflow run promote.yml --ref dev`): it merges into `main`, and `release.yml` creates the tag and Release.
6. Check Actions and the Releases page: the tag `vX.Y.Z` exists, the notes are correct. If not checked, say it has not been checked.
6b. npm: `npm view @winxkin/dlnet version` gives X.Y.Z (the npm job skips silently without its token).
6c. A version is called *stable* only after the QA matrix and the stress rows on the installed product and a run on a real GPU: `dlnet env setup`, `python scripts/verify_gpu.py --zoo 6` (every family of every plugin trains; CI has no GPU) and one `dlnet design` on hyperspectral data. Write the result to `qa/reports/X.Y.Z/summary.md`.
6d. When a release touches `dlnet exp`, `dlnet chat`, the project template or the MCP tools, let a real AI agent run one experiment on real data before the word *stable*: `dlnet project new`, `dlnet exp start ... --agent claude`, then only the command `exp start` prints. The scripted journeys J1-J11 passed while a real agent could not commit, train or merge (BUG-035 to BUG-039 of 2.11.0). Read its transcript: every refusal it met, and every workaround it invented, is a finding.
6e. The QA of the installed product is `python qa/release_qa.py` (skill `release-qa`, `qa/PROCESS.md`): `--level quick` after every `dlnet update`, `full --agent` before the word *stable*. Its `summary.md` verdict is the rule of 6c/6d; do not hand-write *stable*.
7. Auto-merge is delayed (PR still open): after the PR merges, run the `Release` workflow by hand.
8. A faulty release: do not delete or re-push the tag; ship the next patch.
