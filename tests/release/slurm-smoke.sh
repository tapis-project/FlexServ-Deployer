#!/usr/bin/env bash
# A single v2 installation and Tapis qualification entry point.
set -euo pipefail
exec bash "$(dirname -- "$0")/installed-smoke.sh" "$@"
