#!/usr/bin/env bash
# Create the .venv virtual environment and install DLNet (Linux / macOS / Git Bash).
#
#   ./scripts/setup_env.sh            # CPU torch (light, runs anywhere)
#   ./scripts/setup_env.sh --gpu      # PyPI default torch (CUDA build on Linux/Windows)
#   ./scripts/setup_env.sh --no-check # skip the final self-check
#
# Then:  source .venv/bin/activate   and   dlnet selfcheck
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}" # "" = PyPI default
CHECK=1
for a in "$@"; do
  case "$a" in
    --gpu) TORCH_INDEX="" ;;
    --no-check) CHECK=0 ;;
    -h | --help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $a (see --help)" >&2; exit 2 ;;
  esac
done
[ "$(uname -s)" = "Darwin" ] && TORCH_INDEX="" # macOS: the PyPI wheel is already the CPU/MPS build

PY=""
for c in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info < (3, 14) else 1)'; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || { echo "Python 3.10 - 3.13 is required (none found)." >&2; exit 1; }
echo "[env] using $($PY --version) -> $VENV"

"$PY" -m venv "$VENV" || { echo "Creating the venv failed. Debian/Ubuntu: sudo apt install python3-venv" >&2; exit 1; }
if [ -x "$VENV/bin/python" ]; then VPY="$VENV/bin/python"; else VPY="$VENV/Scripts/python.exe"; fi
"$VPY" -m pip install --quiet --upgrade pip

if [ -n "$TORCH_INDEX" ]; then
  echo "[env] installing torch (CPU) from $TORCH_INDEX"
  "$VPY" -m pip install torch --index-url "$TORCH_INDEX" || {
    echo "[env] cannot use $TORCH_INDEX, falling back to torch from PyPI (larger download)" >&2
    "$VPY" -m pip install torch
  }
else
  echo "[env] installing torch from PyPI"
  "$VPY" -m pip install torch
fi
echo "[env] installing DLNet and the remaining dependencies"
"$VPY" -m pip install -e ".[dev,design]"

if [ "$CHECK" = 1 ]; then
  echo "[env] self-check"
  "$VPY" -m dlnet selfcheck
fi
cat <<MSG

Done. Activate the environment:
  Linux/macOS:  source $VENV/bin/activate
  Git Bash:     source $VENV/Scripts/activate
Then try:        dlnet selfcheck
MSG
