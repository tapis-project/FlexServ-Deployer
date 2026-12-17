#!/usr/bin/env bash
set -euo pipefail
: "${FLEXSERV_SHARED_RESOURCE_DIR:?Set the shared root in Tapis or a site module}"
[[ $FLEXSERV_SHARED_RESOURCE_DIR == /* ]] || { echo 'Expected an absolute shared root.' >&2; exit 2; }
exec "$FLEXSERV_SHARED_RESOURCE_DIR/software/flexserv/bin/flexserv-launch" "$@"
