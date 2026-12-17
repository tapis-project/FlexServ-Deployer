#!/usr/bin/env bash
# The cluster catalog is separate from FCS's per-site pack and resource declarations.
load_runtime_site() {
    local catalog=${FLEXSERV_SITE_CONFIG_FILE:?Set FLEXSERV_SITE_CONFIG_FILE to the cluster catalog}
    local source=${FLEXSERV_FCS_SITE_DIR:-$FLEXSERV_JOB_DIR/site} json digest name value
    : "${FLEXSERV_SITE_ID:?Set FLEXSERV_SITE_ID}" "${FLEXSERV_SYSTEM_ID:?Set FLEXSERV_SYSTEM_ID}"
    : "${SLURM_JOB_PARTITION:?Missing Slurm partition}"
    [[ "$catalog" == /* && -f "$catalog" && -r "$catalog" && "$source" == /* && -d "$source" ]] || {
        echo 'Supply an absolute readable catalog path and FCS site directory.' >&2; return 1;
    }
    digest=$(file_sha256 "$catalog") || return
    [[ ${FLEXSERV_SITE_CONFIG_SHA256:-$digest} == "$digest" ]] || {
        echo 'Cluster catalog SHA-256 mismatch.' >&2; return 1;
    }
    export FLEXSERV_SITE_CONFIG_SHA256="$digest"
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
    FLEXSERV_USER_ROOT=$(jq -r .flexserv_user_resource_dir <<< "$json")
    PRI_MODEL_REPO=$(jq -r .private_model_repo_path <<< "$json")
    PUB_MODEL_REPO=$(jq -r .public_model_repo_path <<< "$json")
    FLEXSERV_VENV_ROOT=$(jq -r .venv_root_path <<< "$json")
    FLEXSERV_VLLM_VENV_PATH=$(jq -r .vllm_venv_path <<< "$json")
    FLEXSERV_VENV_PYTHON_INSTALL_DIR=$(jq -r .python_installation_path <<< "$json")
    FLEXSERV_MAX_VENV_ROOT="$FLEXSERV_USER_ROOT/virt_envs/modular-max-$HARDWARE_ENV"
    FLEXSERV_MAX_VENV_PATH="$FLEXSERV_MAX_VENV_ROOT/.venv"
    export FLEXSERV_USER_ROOT PRI_MODEL_REPO PUB_MODEL_REPO FLEXSERV_VENV_ROOT FLEXSERV_VLLM_VENV_PATH
    export FLEXSERV_VENV_PYTHON_INSTALL_DIR FLEXSERV_MAX_VENV_ROOT FLEXSERV_MAX_VENV_PATH
    for name in XDG_CACHE_HOME HF_HOME HF_HUB_CACHE TORCH_HOME TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR VLLM_CACHE_ROOT UV_CACHE_DIR CUDA_CACHE_PATH APPTAINER_CACHEDIR; do
        value=$(jq -er --arg name "$name" '.cache_environment[$name] | select(startswith("/"))' <<< "$json") || return
        export "$name=$value"
    done
    mkdir -p -m 700 "$FLEXSERV_USER_ROOT"
    [[ $(cd "$FLEXSERV_USER_ROOT" && pwd -P) == "$FLEXSERV_USER_ROOT" ]] || {
        echo 'Use a canonical user resource path in the cluster catalog.' >&2; return 1;
    }
    "$FCS_BIN" host check-protected-dir "$FLEXSERV_USER_ROOT" >/dev/null || return
    mkdir -p "$XDG_CACHE_HOME" "$PRI_MODEL_REPO"
    [[ -d "$PUB_MODEL_REPO" ]] || { echo 'Missing site public model pool.' >&2; return 1; }

    # Snapshot host policy once. Only the verified bundle supplies publisher approvals.
    FLEXSERV_JOB_SITE=$(mktemp -d "$FLEXSERV_JOB_DIR/runtime/site.XXXXXXXX") || return
    export FLEXSERV_JOB_SITE
    [[ -f "$source/site_config.yaml" && -f "$source/connections.yaml" ]] || {
        echo 'FLEXSERV_FCS_SITE_DIR requires site_config.yaml and connections.yaml.' >&2; return 1;
    }
    for name in site_config.yaml connections.yaml resources.yaml policy.yaml; do
        if [[ -e "$source/$name" || -L "$source/$name" ]]; then
            [[ -f "$source/$name" ]] || return 1
            cp -- "$source/$name" "$FLEXSERV_JOB_SITE/$name" || return
        fi
    done
    cp -- "$FLEXSERV_JOB_DIR/site/packs.yaml" "$FLEXSERV_JOB_SITE/"
}
