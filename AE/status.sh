#!/usr/bin/env bash
set -euo pipefail
AE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$AE_DIR/.."
exec "${AE_PYTHON:-python3}" "$AE_DIR/scripts/controller.py" status "$@"
