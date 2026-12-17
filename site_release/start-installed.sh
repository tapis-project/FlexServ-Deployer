#!/usr/bin/env bash
# Called only by the site-installed launcher.
install_flexserv() {
    require_commands jq od sha256sum getent date
    valid_port "$LOCAL_PORT" || return 1
    [[ "$STARTUP_TIMEOUT_SECONDS" =~ ^[1-9][0-9]{0,4}$ ]] || return 1
    mkdir -p "$FLEXSERV_JOB_DIR"/{tmp,runtime,logs,reports}
    select_arch
    export GATEWAY_BIN="$FLEXSERV_HOME/bin/flexserv-gateway" FCS_BIN="$FLEXSERV_HOME/bin/fcs"
    "$GATEWAY_BIN" --version
    "$FCS_BIN" --version
    load_runtime_site
    [[ $(realpath -e "$("$GATEWAY_BIN" --show-site-system-config | jq -er .flexserv_shared_resource_dir)") == "$(realpath -e "$FLEXSERV_SHARED_RESOURCE_DIR")" ]] || {
        echo 'Shared root disagrees with the runtime catalog.' >&2; return 1;
    }
    local archives=("$FLEXSERV_HOME"/packs/*.zip)
    PACK_TO_LOAD=$(IFS=';'; printf '%s' "${archives[*]}")
    prepare_selected_packs
    jq -e --argjson count "${#archives[@]}" '.packs|length==$count' "$FLEXSERV_JOB_DIR/runtime/packs.json" >/dev/null
}
