#!/usr/bin/env bash
# Compare both consumers before creating job-scoped operational state.
load_runtime_site() {
    local catalog=${FLEXSERV_SITE_CONFIG_FILE:?Set FLEXSERV_SITE_CONFIG_FILE to the cluster catalog}
    local json digest name value overrides=none
    : "${FLEXSERV_SITE_ID:?Set FLEXSERV_SITE_ID}" "${FLEXSERV_SYSTEM_ID:?Set FLEXSERV_SYSTEM_ID}"
    : "${SLURM_JOB_PARTITION:?Missing Slurm partition}"
    [[ "$catalog" == /* && -f "$catalog" && -r "$catalog" ]] || {
        echo 'Supply an absolute readable v6 site path.' >&2; return 1;
    }
    digest=$(file_sha256 "$catalog") || return
    [[ ${FLEXSERV_SITE_CONFIG_SHA256:-$digest} == "$digest" ]] || {
        echo 'Cluster catalog SHA-256 mismatch.' >&2; return 1;
    }
    if [[ -n ${FLEXSERV_SITE_OVERRIDES_FILE:-} ]]; then
        [[ $FLEXSERV_SITE_OVERRIDES_FILE == /* && -f $FLEXSERV_SITE_OVERRIDES_FILE ]] || return 1
        overrides=$(file_sha256 "$FLEXSERV_SITE_OVERRIDES_FILE") || return
    fi
    [[ ${FLEXSERV_SITE_OVERRIDES_SHA256:-$overrides} == "$overrides" ]] || {
        echo 'Site overrides SHA-256 mismatch.' >&2; return 1;
    }
    export FLEXSERV_SITE_CONFIG_SHA256="$digest" FLEXSERV_SITE_OVERRIDES_SHA256="$overrides"
    export FLEXSERV_SITE_CONFIG_FILE FLEXSERV_SITE_ID FLEXSERV_SYSTEM_ID SLURM_JOB_PARTITION
    "$GATEWAY_BIN" --site-config-info | jq -e --arg hash "$digest" '.mode=="runtime" and .sha256==$hash' >/dev/null || return
    json=$("$FCS_BIN" host show-site-config --format json) || return
    "$GATEWAY_BIN" --show-site-system-config | jq -e --argjson fcs "$json" '. == $fcs' >/dev/null || {
        echo 'Gateway and FCS resolved different cluster settings.' >&2; return 1;
    }
    jq -e --arg site "$FLEXSERV_SITE_ID" --arg system "$FLEXSERV_SYSTEM_ID" --arg part "$SLURM_JOB_PARTITION" '
        .site_id==$site and .system_id==$system and .slurm_partition_id==$part and
        ([.flexserv_user_resource_dir,.private_model_repo_path,.public_model_repo_path,.venv_root_path,
          .vllm_venv_path,.python_installation_path,.private_cache_dir_path] | all(.[]; startswith("/") and length>1))
    ' <<< "$json" >/dev/null || return
    FLEXSERV_SITE_SNAPSHOT_SHA256=$(jq -er --arg site "$digest" --arg overrides "$overrides" '
        select(.site_sha256==$site and (.overrides_sha256 // "none")==$overrides)
        | .snapshot_sha256 | select(test("^[0-9a-f]{64}$"))' <<< "$json") || return
    export FLEXSERV_SITE_SNAPSHOT_SHA256
    FLEXSERV_USER_ROOT=$(jq -r .flexserv_user_resource_dir <<< "$json")
    PRI_MODEL_REPO=$(jq -r .private_model_repo_path <<< "$json")
    PUB_MODEL_REPO=$(jq -r .public_model_repo_path <<< "$json")
    FLEXSERV_VENV_ROOT=$(jq -r .venv_root_path <<< "$json")
    FLEXSERV_VLLM_VENV_PATH=$(jq -r .vllm_venv_path <<< "$json")
    FLEXSERV_VENV_PYTHON_INSTALL_DIR=$(jq -r .python_installation_path <<< "$json")
    FLEXSERV_MAX_VENV_ROOT="$FLEXSERV_USER_ROOT/software/modular-max-$HARDWARE_ENV"
    FLEXSERV_MAX_VENV_PATH="$FLEXSERV_MAX_VENV_ROOT/.venv"
    export FLEXSERV_USER_ROOT PRI_MODEL_REPO PUB_MODEL_REPO FLEXSERV_VENV_ROOT FLEXSERV_VLLM_VENV_PATH
    export FLEXSERV_VENV_PYTHON_INSTALL_DIR FLEXSERV_MAX_VENV_ROOT FLEXSERV_MAX_VENV_PATH
    for name in XDG_CACHE_HOME HF_HOME HF_HUB_CACHE TORCH_HOME TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR VLLM_CACHE_ROOT UV_CACHE_DIR CUDA_CACHE_PATH APPTAINER_CACHEDIR; do
        value=$(jq -er --arg name "$name" '.cache_environment[$name] | select(startswith("/"))' <<< "$json") || return
        export "$name=$value"
    done
    (umask 077; mkdir -p "$FLEXSERV_USER_ROOT") || return
    [[ $(cd "$FLEXSERV_USER_ROOT" && pwd -P) == "$FLEXSERV_USER_ROOT" ]] || {
        echo 'Use a canonical user resource path in the cluster catalog.' >&2; return 1;
    }
    "$FCS_BIN" host check-protected-dir "$FLEXSERV_USER_ROOT" >/dev/null || return
    mkdir -p "$XDG_CACHE_HOME" "$PRI_MODEL_REPO"
    [[ -d "$PUB_MODEL_REPO" ]] || { echo 'Missing site public model pool.' >&2; return 1; }
}
