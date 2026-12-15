---
name: setup-env
description: Create or fix a reproducible Python environment (.venv) for DLNet on Linux/macOS/Windows, without committing the venv.
triggers: venv, virtualenv, environment, install, requirements, setup, selfcheck, torch
---
# Python environment

**Never commit `.venv`** (6 GB, `libtorch_cuda.so` is 520 MB against GitHub's 100 MB/file limit; absolute paths and per-OS binaries). The goal "pull and it runs" is met by scripts:

0. The simple path (preferred): Python 3.12 (`.python-version`) → `python -m venv .venv` → activate → `pip install -r requirements.txt` → `python -m dlnet selfcheck`. `requirements.txt` pins checked `name==version`; when changing a version, update both `requirements*.txt` and the version that has run in CI (the `test_env_setup` test catches missing or unpinned entries).
1. One-command option: `./scripts/setup_env.sh` (Linux/macOS) or `scripts\setup_env.ps1` (Windows), `--gpu`/`-Gpu` for CUDA torch, then activate `.venv` and run `dlnet selfcheck`.
2. Dependencies: `pyproject.toml` (extras `design`, `dev`, unpinned) is the list of names; `requirements*.txt` are the pinned versions for Python 3.12. Adding a library: add it to both (a test catches a mismatch).
3. torch is installed first from the CPU index (`download.pytorch.org/whl/cpu`), and falls back to PyPI on a network error. macOS always uses PyPI.
4. After changing the scripts or dependencies: run the script on a clean copy (git-tracked files only) then `dlnet selfcheck`; the CI job `env-setup` verifies on three operating systems, read its result before saying "it works".
5. Common problems: missing `python3-venv` (Debian/Ubuntu: `sudo apt install python3-venv`); PowerShell blocks scripts (use `-ExecutionPolicy Bypass`); Python outside 3.10-3.13; a network blocking pytorch.org (the script falls back to PyPI, which is heavier).
