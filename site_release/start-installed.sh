#!/usr/bin/env bash
# Called only by the site-installed launcher.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/common.sh"
source "$script_dir/runtime.sh"
source "$script_dir/site-config.sh"

check_installed_libraries() {
    local file deps
    for file in "$FLEXSERV_HOME/bin/"{fcs,flexserv-gateway,liball_smi_amd.so}; do
        [[ -r $file && -x $file ]] || { echo "Missing installed runtime file: $file" >&2; return 1; }
        deps=$(LC_ALL=C ldd "$file" 2>&1) || [[ $deps == *'statically linked'* || $deps == *'not a dynamic executable'* ]] || {
            echo "Cannot inspect $file on $(hostname): $deps" >&2; return 1;
        }
        [[ $deps != *'not found'* ]] || { echo "Missing library for $file on $(hostname): $deps" >&2; return 1; }
    done
}

install_flexserv() {
    require_commands jq od sha256sum getent date ldd
    valid_port "$LOCAL_PORT" || return 1
    [[ "$STARTUP_TIMEOUT_SECONDS" =~ ^[1-9][0-9]{0,4}$ ]] || return 1
    mkdir -p "$FLEXSERV_JOB_DIR"/{tmp,runtime,logs,reports}
    select_arch
    export GATEWAY_BIN="$FLEXSERV_HOME/bin/flexserv-gateway" FCS_BIN="$FLEXSERV_HOME/bin/fcs"
    check_installed_libraries
    "$GATEWAY_BIN" --version
    "$FCS_BIN" --version
    load_runtime_site
    [[ $(realpath -e "$("$GATEWAY_BIN" --show-site-system-config | jq -er .flexserv_shared_resource_dir)") == "$(realpath -e "$FLEXSERV_SHARED_RESOURCE_DIR")" ]] || {
        echo 'Shared root disagrees with the runtime catalog.' >&2; return 1;
    }
    if [[ $FLEXSERV_PREPARE_BACKENDS == 1 ]]; then
        # FCS checks the configured path and canonicalizes it after admission.
        FLEXSERV_VLLM_VENV_PHYSICAL=$(realpath -e "$FLEXSERV_VLLM_VENV_PATH")
        [[ -x $FLEXSERV_VLLM_VENV_PATH/bin/vllm && -x $FLEXSERV_VLLM_VENV_PATH/bin/python ]] || {
            echo "Missing site vLLM environment under $FLEXSERV_VLLM_VENV_PATH" >&2; return 1;
        }
        export FLEXSERV_VLLM_VENV_PHYSICAL PYTHONDONTWRITEBYTECODE=1
        export FLEXSERV_ACCELERATOR_BACKEND=${FLEXSERV_ACCELERATOR_BACKEND:-cuda}
    fi
    local archives=("$FLEXSERV_HOME"/packs/*.zip)
    local PACK_TO_LOAD
    # shellcheck disable=SC2034  # consumed by prepare_selected_packs in runtime.sh
    PACK_TO_LOAD=$(IFS=';'; printf '%s' "${archives[*]}")
    prepare_selected_packs
    jq -e --slurpfile build "$FLEXSERV_HOME/BUILD.json" '
      (.packs | map(.pin + {zip_sha256}) | sort_by(.id)) ==
      ($build[0].packs | map({id,version,sha256,publisher_pub,zip_sha256}) | sort_by(.id))' \
      "$FLEXSERV_JOB_DIR/runtime/packs.json" >/dev/null || {
        echo 'FCS startup inventory differs from the installed release.' >&2; return 1;
    }
}
