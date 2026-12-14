#!/usr/bin/env bash
set -euo pipefail
AE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Compatibility entry point for existing Slurm submissions.
exec "${AE_PYTHON:-python3}" "$AE_DIR/scripts/a800_single.py" "$@"
