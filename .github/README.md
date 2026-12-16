# Branch flow and CI/CD

There are only two branches: `dev` (development, direct pushes) and `main` (stable, no direct pushes).
Do not create other long-lived branches. When `dev` is pushed and CI is green, `promote.yml` opens a `dev -> main` PR and merges it.

## One-time manual setup on GitHub
1. **Settings -> Actions -> General -> Workflow permissions**: *Read and write permissions*, and tick
   *Allow GitHub Actions to create and approve pull requests*.
2. **Settings -> General -> Pull Requests**: enable *Allow auto-merge*; turn OFF *Automatically delete head branches*
   (if it is on, `dev` may be deleted after a merge).
3. **Settings -> Branches** (or Rulesets), rule for `main`:
   - Require a pull request before merging
   - Require status checks: `lint`, `typecheck (mypy)`, `test (py3.10)`, `test (py3.11)`, `test (py3.12)`, `regression`, `e2e`
   - Block force pushes and branch deletion
4. Rule for `dev`: require status checks (`lint`, `test ...`, `regression`, `e2e`), block force pushes and branch deletion.
5. Make `dev` the default branch.
6. **Settings -> Rules -> Rulesets -> New tag ruleset**: pattern `v*`, block deletion and updates of tags (release tags are immutable). `release.yml` can still create tags (do not put the bot on the creation block list).
7. The release uses `GITHUB_TOKEN` with `contents: write` (already granted by the Workflow permissions in step 1).

Note: CI has no `pull_request` trigger (a PR created by `GITHUB_TOKEN` has never run any job). The checks
(`lint`, `test`, `regression`, `e2e`) run on pushes to `dev` and attach to the exact SHA, so they still satisfy the merge rule for `main`.

## CI jobs
| Job | What it runs | Purpose |
|---|---|---|
| `lint` | `ruff check`, `ruff format --check`, `shellcheck` | style, static errors, shell scripts |
| `typecheck (mypy)` | `mypy` (modules not clean yet are exempt in `pyproject.toml`) | type errors |
| `test (py3.10-3.12)` | `pytest -m "not e2e"` with CPU torch; **fails if any test is skipped** | unit + regression on 3 Python versions |
| `regression` | `pytest -m regression` | a separate name, so an old bug coming back is obvious |
| `e2e` | `pytest -m e2e` | real CLI -> exported package -> `pytest` and `train.py` inside the package (tabular + HSI) |

Every week (Monday 03:17 UTC) CI reruns on the default branch to catch breakage from torch/scikit-learn upgrades.
`promote.yml` calls `ci.yml`, so `dev -> main` only happens when every job above is green.

## Release
`promote.yml` calls `release.yml` right after dev is merged into main. `release.yml` reads `version` in `pyproject.toml`;
if there is no tag `vX.Y.Z` yet, it checks (`scripts/release.py check`), builds the wheel, test-installs it, then creates the tag and the
GitHub Release with notes taken from `CHANGELOG.md`. Manual run: **Actions -> Release -> Run workflow** (use it when auto-merge is delayed).
Full procedure: `agent.md` §11.2 and `skills/release/SKILL.md`.
