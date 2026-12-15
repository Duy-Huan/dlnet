# Unreleased

Draft for the next version: `python scripts/release.py bump X.Y.Z` creates `docs/releases/vX.Y.Z.md` from the CHANGELOG section; copy the upgrade notes and the unverified items from this file into it.

## What changed

See `CHANGELOG.md`, section `[Unreleased]`.

## Upgrade notes

- `promote.yml` is manual now (`workflow_dispatch`): a push to `dev` only runs CI.
- `dlnet update --yes` and `dlnet uninstall --yes` pass `-y` to `apt` / `dnf`.

## Not verified

- The rpm / deb install detection under `/opt/dlnet` was checked on the CI containers, not on every distribution.
