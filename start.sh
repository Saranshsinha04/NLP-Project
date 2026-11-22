#!/usr/bin/env sh
# One-step launcher for the ClaimPreserve full Docker stack (FastAPI + Next.js).
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

GPU=0
DETACH=""

for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    -d|--detach) DETACH="-d" ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--gpu] [-d|--detach]" >&2
      exit 2
      ;;
  esac
done

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not running. Start Docker Desktop / dockerd and retry." >&2
  exit 1
fi

echo "Web UI:      http://localhost:3000"
echo "API Docs:    http://localhost:8000/docs"
echo "API Health:  http://localhost:8000/api/health"

if [ "$GPU" -eq 1 ]; then
  echo "Starting ClaimPreserve stack with NVIDIA CUDA GPU override..."
  exec docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build $DETACH
else
  echo "Starting ClaimPreserve stack (CPU default)..."
  exec docker compose -f docker-compose.yml up --build $DETACH
fi
