---
name: git-dev-main
description: DLNet's Git workflow - only two branches, dev and main; when CI is green, dev is promoted to main automatically.
triggers: git, branch, dev, main, commit, push, CI, promote, merge
---
# Git dev → main

**There are only two branches: `dev` and `main`. Do not create any other branch.**

0. User-visible change: add a line to `CHANGELOG.md` `[Unreleased]`.
1. Work on `dev`: `git checkout dev && git pull origin dev`.
2. **Before pushing, run CI locally**: `python scripts/ci_local.py` (lint, format, version and docs checks, regression; about 3 minutes). For large code changes or before a release: `python scripts/ci_local.py --full` (the full test suite as in CI). Install once with `python scripts/ci_local.py --install` so that every `git push` runs these gates automatically (hook `scripts/hooks/pre-push`; a push that only changes `examples/` data/results runs the `--quick` variant). Do not use `--no-verify` to bypass; if it must be used, say so in the report. Use `python3 -m pytest`, not the `pytest` binary, because of environment mismatch.
3. Clear commits (one change per commit), `git push -u origin dev`. If a push fails because of the network, retry up to 4 times (2s, 4s, 8s, 16s).
4. `promote.yml` calls CI itself; if green, it creates a `dev → main` PR and merges it, then `release.yml` creates the tag/Release if the version is new. Never push directly to `main`. Releasing: skill `release`.
5. Check the Actions results before saying "it is on main". If not checked, say it has not been checked.
6. Do not commit raw data, keys or secrets. Run results are stored outside the repo.
7. Manual GitHub setup (Actions permissions, auto-merge, branch protection): `.github/README.md`.
8. Any branch other than `dev`/`main` (including ones created by tools) must be deleted: `git push origin --delete <name>`. If the server returns 403, stop and tell the user to delete it on GitHub; do not look for a workaround.
