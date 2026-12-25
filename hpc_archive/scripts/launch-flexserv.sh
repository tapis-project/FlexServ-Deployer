#!/usr/bin/env bash
# Bash owns Slurm orchestration; Gateway/FCS own identities, policies and processes.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/common.sh"

prepare_rank_context() {
    local policy=$1 bind raw
    mkdir -p "$policy/work" "$policy/runtimes"; chmod 700 "$policy"
    bind=${FLEXSERV_SERVICE_BIND:-127.0.0.1}
    raw=${FLEXSERV_GPU_DEVICES:-${CUDA_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-${ZE_AFFINITY_MASK:-}}}}
    [[ -n "$raw" ]] || { echo 'Set FLEXSERV_GPU_DEVICES to the Slurm-approved device IDs.' >&2; return 1; }
    valid_port "$FLEXSERV_SERVICE_PORT_START" && valid_port "$FLEXSERV_SERVICE_PORT_END" || return 1
    FLEXSERV_JOB_CONTEXT=$(jq -cn --arg output "$policy" \
        --arg principal workflow --arg root "$policy/runtimes" \
        --arg venv "$FLEXSERV_VLLM_VENV_PATH" --arg private "$PRI_MODEL_REPO" --arg public "$PUB_MODEL_REPO" \
        --arg uv "$HOME/.local/bin/uv" --arg hardware "$HARDWARE_ENV" --arg backend "$FLEXSERV_ACCELERATOR_BACKEND" \
        --arg devices "$raw" --arg bind "$bind" --arg host "$bind" \
        --argjson start "$FLEXSERV_SERVICE_PORT_START" --argjson end "$FLEXSERV_SERVICE_PORT_END" \
        --argjson credential "$([[ -n ${FCS_VLLM_API_KEY:-} ]] && echo true || echo false)" \
        -f "$FLEXSERV_JOB_DIR/scripts/host-request.jq") || return
    export FLEXSERV_JOB_CONTEXT
}

fcs_worker() {
    export FLEXSERV_JOB_DIR=$1
    check_platform
    local runtime=$2 rank=${SLURM_PROCID:?Missing Slurm rank}
    [[ "$rank" =~ ^[0-9]+$ ]] || return 1
    FCS_BIN="$FLEXSERV_HOME/bin/fcs"
    check_installed_libraries || return
    printf 'rank=%s home=%s snapshot=%s\n' "$rank" "$FLEXSERV_HOME" "$FLEXSERV_SITE_SNAPSHOT_SHA256"
    export ALL_SMI_AMD_PLUGIN="$FLEXSERV_HOME/bin/liball_smi_amd.so"
    jq -e --arg arch "linux_$(uname -m)" '.platform.sys_arch==$arch' "$FLEXSERV_HOME/installation.yaml" >/dev/null || return 1
    local site=${FLEXSERV_SITE_CONFIG_FILE:?Missing v6 site file} tls port path packs
    local args=(serve)
    tls=$(jq -er .tls_dir "$runtime/job-launch.json") || return
    port=$(jq -er .fcs_port "$runtime/job-launch.json") || return
    valid_port "$port" || return 1
    packs=$(jq -ce '.packs | select(length>0)' "$FLEXSERV_JOB_DIR/runtime/packs.json") || return
    while IFS= read -r path; do args+=(--pack "$path"); done < <(jq -r '.[].path' <<< "$packs")
    if [[ -n ${FLEXSERV_ADDITIONAL_PACK_IDS:-} ]]; then
        local rank_store="$runtime/packs-$rank"
        mkdir -m 700 "$rank_store" || return
        args+=(--pack-dir "$rank_store")
    fi
    unset FLEXSERV_JOB_CONTEXT
    if [[ "$FLEXSERV_PREPARE_BACKENDS" == 1 ]]; then
        [[ $(realpath -e "$FLEXSERV_VLLM_VENV_PATH") == "$FLEXSERV_VLLM_VENV_PHYSICAL" ]] || {
            echo "vLLM selection changed during startup on rank $rank." >&2; return 1;
        }
        prepare_rank_context "$runtime/work/host-$rank" || return
        args+=(--job-context-env FLEXSERV_JOB_CONTEXT)
    fi
    args+=(--site "$site" --bootstrap "$runtime/job/bootstrap.json"
           --cert "$tls/certs/rank$rank.pem" --key "$tls/certs/rank$rank.key"
           --bind "0.0.0.0:$port" --wait "${STARTUP_TIMEOUT_SECONDS:-120}s"
           --network-state "$runtime/network-$rank" --log-dir "$runtime/logs/rank-$rank"
           --job-dir "$FLEXSERV_JOB_DIR/runtime/job-files")
    unset FLEXSERV_TRUST_REMOTE_CODE
    unset FLEXSERV_MODEL_ID FLEXSERV_BACKEND FLEXSERV_DECISIONS_FILE FLEXSERV_OWNER
    unset FLEXSERV_ADMIN_SECRET FCS_MCP_TOKEN FLEXSERV_TOKEN RAND_TOKEN GATEWAY_VLLM_API_KEY PACK_TO_LOAD
    exec "$FCS_BIN" "${args[@]}"
}
wait_marker() {
    local marker=$1 end=$((SECONDS+STARTUP_TIMEOUT_SECONDS))
    while [[ ! -f "$marker" ]]; do
        kill -0 "$GATEWAY_PID" 2>/dev/null || { wait "$GATEWAY_PID"; return 1; }
        if [[ -n ${SRUN_PID:-} ]] && ! kill -0 "$SRUN_PID" 2>/dev/null; then
            echo 'FCS exited before registration. Check logs/fcs.log.' >&2; return 1
        fi
        [[ ! -f "$FLEXSERV_RUNTIME/failed.json" ]] || { echo 'Gateway initialization failed; inspect logs.' >&2; return 1; }
        (( SECONDS < end )) || { echo "Startup timed out waiting for ${marker##*/}." >&2; return 1; }
        sleep 0.2
    done
}
# A caller may name additional pack IDs, never arbitrary tool patterns. Admission
# still requires the signed archive, site policy and unanimous rank confirmation.
job_tool_grants() {
    jq -ce --arg requested "${FLEXSERV_ADDITIONAL_PACK_IDS:-}" '
        def related($a; $b):
            $a==$b or ($a | startswith($b+".")) or ($b | startswith($a+"."));
        (.packs | map(.pin.id)) as $startup |
        ($startup + ["gateway","task","process","io.flexserv.base"] + .visible_tools) as $reserved |
        ($requested | split(",")) as $ids |
        if ($ids | length) + ($startup | length) > 16 then error("Too many pack IDs")
        else . end |
        (reduce $ids[] as $id ([];
            if ($id | length > 128 or (test("^[a-z0-9_]+([.][a-z0-9_]+)+$")|not))
                or any(($reserved + .)[]; related(.; $id))
            then error("Invalid or overlapping additional pack ID")
            else . + [$id] end
        )) as $extra |
        .visible_tools + ($extra | map(. + ".*")) +
          ["gateway.operations.status","gateway.operations.result","gateway.operations.cancel","gateway.operations.list"] | unique
    ' "$FLEXSERV_JOB_DIR/runtime/packs.json"
}

prepare_job_pack_store() {
    unset GATEWAY_PACK_DIR GATEWAY_PACK_FCS GATEWAY_PACK_SITE GATEWAY_PACK_PINNED GATEWAY_PACK_WATCH_DIR
    [[ -n ${FLEXSERV_ADDITIONAL_PACK_IDS:-} ]] || return 0
    GATEWAY_PACK_DIR="$FLEXSERV_RUNTIME/gateway-packs"
    GATEWAY_PACK_WATCH_DIR="$FLEXSERV_JOB_DIR/runtime/pack-inbox"
    GATEWAY_PACK_FCS="${FCS_BIN:?Missing installed FCS}"
    GATEWAY_PACK_PINNED=$(jq -er '
        [.packs[].path] | select(length>0 and all(.[]; startswith("/") and (contains(":")|not))) | join(":")
    ' "$FLEXSERV_JOB_DIR/runtime/packs.json") || {
        echo 'Expected absolute startup pack paths without colons.' >&2; return 1;
    }
    mkdir -m 700 "$GATEWAY_PACK_DIR" "$GATEWAY_PACK_WATCH_DIR" || return
    export GATEWAY_PACK_DIR GATEWAY_PACK_FCS GATEWAY_PACK_WATCH_DIR GATEWAY_PACK_PINNED
    printf 'Additional signed packs can be placed in %s\n' "$GATEWAY_PACK_WATCH_DIR"
}

prepare_job_config() {
    local job end_text end now node rank=0 tools packs
    job=$(TZ=UTC scontrol show job -o "$SLURM_JOB_ID")
    end_text=$(printf '%s\n' "$job" | tr ' ' '\n' | sed -n 's/^EndTime=//p')
    end=$(utc_epoch "$end_text") || return
    end=$((end-10)); now=$(date -u +%s)
    if [[ -n ${RUN_SECONDS:-} ]]; then
        [[ "$RUN_SECONDS" =~ ^[1-9][0-9]{0,6}$ ]] || { echo 'Invalid RUN_SECONDS.' >&2; return 1; }
        (( now+RUN_SECONDS >= end )) || end=$((now+RUN_SECONDS))
    fi
    (( end > now )) || { echo 'No job walltime remains.' >&2; return 1; }
    while IFS= read -r node; do
        [[ "$node" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo 'Invalid Slurm node name.' >&2; return 1; }
        rank=$((rank+1))
    done < "$FLEXSERV_RUNTIME/nodes.txt"
    (( rank > 0 )) && [[ $(LC_ALL=C sort -u "$FLEXSERV_RUNTIME/nodes.txt" | wc -l) -eq "$rank" ]] || {
        echo 'Empty or duplicate Slurm node list.' >&2; return 1;
    }
    local port=${FLEXSERV_FCS_PORT:-18200} fae=${FLEXSERV_FAE_HOST:-$(head -n 1 "$FLEXSERV_RUNTIME/nodes.txt")}
    valid_port "$port" && [[ "$port" != "${LOCAL_PORT:-}" ]] || { echo 'Invalid FCS port.' >&2; return 1; }
    packs=$(jq -ce '[.packs[].pin] | select(length>0 and all(.[]; .id and .version and .sha256 and .publisher_pub))' "$FLEXSERV_JOB_DIR/runtime/packs.json") || return
    tools=$(job_tool_grants) || return
    jq -n --arg job "$SLURM_JOB_ID" --arg run "$FLEXSERV_RUN_ID" --arg runtime "$FLEXSERV_RUNTIME" \
        --arg root "$FLEXSERV_USER_ROOT" --arg fae "$fae" --argjson port "$port" --arg until "$(utc_timestamp "$end")" --arg principal "$MCP_PRINCIPAL" \
        --argjson packs "$packs" \
        --argjson timeout "$STARTUP_TIMEOUT_SECONDS" --argjson tools "$tools" \
        -f "$FLEXSERV_JOB_DIR/scripts/job-launch.jq" > "$FLEXSERV_RUNTIME/job-launch.json"
    chmod 600 "$FLEXSERV_RUNTIME/job-launch.json"
}
# The installed launcher creates a private job directory inside the scheduler's
# working directory. File inputs were staged in that parent before it changed directory.
prepare_deployment() {
    export FLEXSERV_OWNER="$MCP_PRINCIPAL"
    if [[ -n ${FLEXSERV_DECISIONS_FILE:-} ]]; then
        local path=$FLEXSERV_DECISIONS_FILE
        if [[ $path != /* ]]; then path="$(dirname -- "$FLEXSERV_JOB_DIR")/$path"; fi
        if [[ ! -f "$path" || ! -r "$path" ]]; then
            echo 'The deployment decisions must be a readable regular file.' >&2
            return 1
        fi
        export FLEXSERV_DECISIONS_FILE="$path"
        unset FLEXSERV_MODEL_ID FLEXSERV_BACKEND
        echo 'Using the decisions file. The model and backend parameters are ignored.' >&2
    elif [[ -n ${FLEXSERV_MODEL_ID:-} ]]; then
        export FLEXSERV_MODEL_ID
        export FLEXSERV_BACKEND=${FLEXSERV_BACKEND:-auto}
        case "$FLEXSERV_BACKEND" in
            auto|vllm|sglang) ;;
            *) echo 'Choose auto, vllm or sglang as the backend.' >&2; return 1 ;;
        esac
        unset FLEXSERV_DECISIONS_FILE
    else
        unset FLEXSERV_MODEL_ID FLEXSERV_BACKEND FLEXSERV_DECISIONS_FILE
    fi
}

launch_flexserv() {
    prepare_deployment || return 1
    FLEXSERV_RUN_ID="run-$(secure_random_hex 16)" || return
    export FLEXSERV_RUN_ID
    export FLEXSERV_RUNTIME="$FLEXSERV_USER_ROOT/runs/$FLEXSERV_RUN_ID"
    local path
    for path in runs config/tls artifacts; do
        no_link_path "$FLEXSERV_USER_ROOT" "$path" || return 1
        mkdir -p "$FLEXSERV_USER_ROOT/$path"
    done
    mkdir -m 700 "$FLEXSERV_RUNTIME" "$FLEXSERV_USER_ROOT/config/tls/$FLEXSERV_RUN_ID" "$FLEXSERV_USER_ROOT/artifacts/$FLEXSERV_RUN_ID"
    mkdir -p "$FLEXSERV_USER_ROOT/artifacts/$FLEXSERV_RUN_ID/reports" "$FLEXSERV_RUNTIME/logs" "$FLEXSERV_JOB_DIR/runtime/job-files"
    scontrol show hostnames "$SLURM_JOB_NODELIST" > "$FLEXSERV_RUNTIME/nodes.txt"
    chmod 600 "$FLEXSERV_RUNTIME/nodes.txt"
    prepare_job_config
    prepare_job_pack_store
    local bind=${GATEWAY_BIND_HOST:-0.0.0.0} args=() network origin
    for network in ${FLEXSERV_TRUSTED_PROXY_NETWORKS:-}; do args+=(--trusted-proxy-network "$network"); done
    for network in ${FLEXSERV_LOGIN_PUBLIC_HOSTS:-}; do args+=(--mcp-allowed-host "$network:${LOGIN_PORT:-$LOCAL_PORT}"); done
    for origin in ${FLEXSERV_MCP_ALLOWED_ORIGINS:-}; do args+=(--mcp-allowed-origin "$origin"); done
    if [[ "$ENABLE_HTTPS" == 1 ]]; then args+=(--cert "$TLS_CERT" --key "$TLS_KEY")
    else args+=(--allow-insecure-public-http); fi
    if [[ -n ${FCS_VLLM_API_KEY:-} ]]; then export GATEWAY_VLLM_API_KEY="$FCS_VLLM_API_KEY"; fi
    export FCS_MCP_TOKEN="$RAND_TOKEN" FLEXSERV_TOKEN="$RAND_TOKEN"
    export FLEXSERV_ADMIN_SECRET=${FLEXSERV_ADMIN_SECRET:-$(secure_random_hex)}
    mkdir -p "$PRI_MODEL_REPO"
    "$GATEWAY_BIN" --slurm-job-config "$FLEXSERV_RUNTIME/job-launch.json" \
        --host "$bind" --port "$LOCAL_PORT" --workers 2 \
        --mcp-allowed-host "localhost:$LOCAL_PORT" --mcp-allowed-host "127.0.0.1:$LOCAL_PORT" \
        --mcp-allowed-host "$NODE_HOSTNAME_DOMAIN:$LOCAL_PORT" \
        --mcp-allowed-host "${OSC_ONDEMAND_HOST:-ondemand.osc.edu}" \
        --mcp-allowed-host "${FLEXSERV_PUBLIC_HOST:-$NODE_HOSTNAME_DOMAIN}:${LOGIN_PORT:-$LOCAL_PORT}" \
        --log-file "$FLEXSERV_RUNTIME/logs/gateway.log" --trace-log-file "$FLEXSERV_RUNTIME/logs/trace.log" \
        --startup-lock-file "$FLEXSERV_RUNTIME/start.lock" --readiness-lock-file "$FLEXSERV_RUNTIME/ready.lock" \
        --runtime-config-dir "$FLEXSERV_RUNTIME/gateway" --fetch-state-dir "$FLEXSERV_RUNTIME/fetch" \
        --pub-model-repo "$PUB_MODEL_REPO" --pri-model-repo "$PRI_MODEL_REPO" \
        ${args[@]+"${args[@]}"} >> "$FLEXSERV_JOB_DIR/logs/gateway-startup.log" 2>&1 &
    GATEWAY_PID=$!
    wait_marker "$FLEXSERV_RUNTIME/config-ready.json"
    local count
    count=$(wc -l < "$FLEXSERV_RUNTIME/nodes.txt")
    (unset FLEXSERV_MODEL_ID FLEXSERV_BACKEND FLEXSERV_DECISIONS_FILE FLEXSERV_OWNER
    unset FLEXSERV_ADMIN_SECRET FCS_MCP_TOKEN FLEXSERV_TOKEN RAND_TOKEN GATEWAY_VLLM_API_KEY PACK_TO_LOAD
    unset GATEWAY_PACK_DIR GATEWAY_PACK_FCS GATEWAY_PACK_PINNED GATEWAY_PACK_WATCH_DIR
    exec srun --overlap --exact --nodes="$count" --ntasks="$count" --ntasks-per-node=1 \
        --cpus-per-task="$FCS_CPUS_PER_TASK" --kill-on-bad-exit=1 --export=ALL \
        bash "$FLEXSERV_JOB_DIR/app/run_flexserv.sh" --fcs-worker "$FLEXSERV_RUNTIME" \
        >> "$FLEXSERV_JOB_DIR/logs/fcs.log" 2>&1) &
    SRUN_PID=$!
    wait_marker "$FLEXSERV_RUNTIME/ready.json"
}
wait_for_services() {
    while kill -0 "$GATEWAY_PID" 2>/dev/null && kill -0 "$SRUN_PID" 2>/dev/null; do sleep 1; done
    echo 'A main service exited; shutting down this job run.' >&2
    if kill -0 "$GATEWAY_PID" 2>/dev/null; then wait "$SRUN_PID"; else wait "$GATEWAY_PID"; fi
}
cleanup_flexserv() {
    local pid end=$((SECONDS+5)) parent leaf
    for pid in ${TUNNEL_PIDS[@]+"${TUNNEL_PIDS[@]}"} "${SRUN_PID:-}" "${GATEWAY_PID:-}"; do
        [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in ${TUNNEL_PIDS[@]+"${TUNNEL_PIDS[@]}"} "${SRUN_PID:-}" "${GATEWAY_PID:-}"; do
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null && (( SECONDS < end )); do sleep 0.1; done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    if [[ -n ${FLEXSERV_RUN_ID:-} ]]; then
        [[ "$FLEXSERV_RUN_ID" =~ ^run-[a-f0-9]{32}$ ]] || { echo 'Invalid owned run ID.' >&2; return 1; }
        parent="$FLEXSERV_USER_ROOT/config/tls"; leaf="$parent/$FLEXSERV_RUN_ID"
        no_link_path "$FLEXSERV_USER_ROOT" "config/tls/$FLEXSERV_RUN_ID" || return 1
        [[ ! -L "$FLEXSERV_JOB_DIR/tmp" && ! -L "$parent" && ! -L "$leaf" ]] || {
            echo 'Refusing linked TLS cleanup path.' >&2; return 1;
        }
        rm -rf -- "$leaf"

    fi
    concrete_cleanup_site_resources
}
