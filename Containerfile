# DLNet in a container (Podman or Docker), CPU. The official image: the dashboard AND the MCP server.
#
#   podman build -t dlnet -f Containerfile .
#   podman run -d --init --name dlnet -p 127.0.0.1:8780:8780 -p 127.0.0.1:8781:8781 \
#       -v dlnet-work:/workspace:Z dlnet           # dashboard http://127.0.0.1:8780/, MCP http://127.0.0.1:8781/mcp
#   podman run --rm --userns=keep-id:uid=1000,gid=1000 -v ./work:/workspace:Z dlnet design --data data.csv --target y --budget 10m --out runs/a
#
# With no command the image runs `dlnet ui`, which starts the MCP server (`dlnet serve`) inside the
# container and shows it, its token, its clients and its tool calls on the dashboard. Any other
# command is the `dlnet` CLI. The token is made once and kept in the volume (or set it with
# -e DLNET_TOKEN=...). Compose file: compose.yaml; systemd (Quadlet): packaging/container/.
#
# GPU: add `--device nvidia.com/gpu=all` (Podman + CDI) or `--gpus all` (Docker). On the first start with a GPU
# the dashboard scans it and installs the matching PyTorch into /workspace/.env (a volume, so once);
# `dlnet env status` shows the result, DLNET_AUTO_ENV=0 turns it off.
#
# The program runs as the user `dlnet` (uid/gid 1000), never as root. The named volumes (/workspace, /colab)
# are created owned by that user. For a folder of yours (bind mount) make it writable for uid 1000:
#   rootless Podman:  -v ./work:/workspace:Z --userns=keep-id:uid=1000,gid=1000   (files stay yours)
#   Docker:           chown -R 1000:1000 ./work   (or run with --user "$(id -u):$(id -g)")
# Tested by scripts/test_container.py (CI job "container"). Details: doc/install.md.

FROM docker.io/library/python:3.12-slim

LABEL org.opencontainers.image.title="DLNet" \
      org.opencontainers.image.description="Turns a dataset into Top-K PyTorch baselines (CPU)" \
      org.opencontainers.image.source="https://github.com/Duy-Huan/DLNet"

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/dlnet \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/.mpl \
    DLNET_UI_BIND=0.0.0.0 \
    DLNET_CONTAINER=1 \
    DLNET_COLAB_DIR=/colab \
    DLNET_UI_STATE=/workspace/jobs/dashboard.json

WORKDIR /opt/dlnet

# dependencies first (a code change does not download torch again); torch from the CPU index:
# the CUDA wheels are several GB and a container on a laptop has no GPU by default
COPY requirements.txt requirements-bundle.txt ./
RUN pip install "torch==2.15.0" --index-url "${TORCH_INDEX}" \
 && pip install -r requirements.txt -r requirements-bundle.txt
# Google Colab as a training machine (Lab page): the `colab` program; keyrings.alt keeps its login in a file
# (no desktop keyring in a container). The login lives in its own volume, /colab (mode 0700).
RUN pip install google-colab-cli keyrings.alt

COPY pyproject.toml README.md ./
COPY dlnet ./dlnet
# a fixed non-root user: the code under /opt/dlnet and the site-packages stay root-owned (read-only for it)
RUN groupadd --gid 1000 dlnet \
 && useradd --uid 1000 --gid 1000 --home-dir "${HOME}" --create-home --shell /usr/sbin/nologin dlnet \
 && pip install --no-deps . \
 && rm -rf build ./*.egg-info \
 && mkdir -p /workspace /colab \
 && chown 1000:1000 /workspace /colab \
 && chmod 0755 /workspace \
 && chmod 0700 /colab \
 && dlnet --version

USER 1000:1000

WORKDIR /workspace
VOLUME ["/workspace", "/colab"]
# 8780: dlnet ui, 8781: dlnet serve
EXPOSE 8780 8781

ENTRYPOINT ["dlnet"]
# the dashboard on 8780 (it starts the MCP server on 8781); any command after the image name replaces this
CMD ["ui", "--workspace", "/workspace", "--no-browser"]
