#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
scratch=$(mktemp -d "$RUNNER_TEMP/site-test.XXXXXXXX")
unzip -q dist/Tapis-FlexServ.zip -d "$scratch/tapis"
unzip -q dist/FlexServ-install.zip -d "$scratch/install"
version=$(jq -er .version "$scratch/install/BUILD.json")
if [[ ${1:-} == --cluster ]]; then
    : "${SLURM_JOB_ID:?Use an allocated runner}" "${FLEXSERV_SHARED_RESOURCE_DIR:?}"
    : "${FLEXSERV_SYSTEM_ID:?}" "${SLURM_JOB_PARTITION:?}"
    active="$FLEXSERV_SHARED_RESOURCE_DIR/software/flexserv/systems/$FLEXSERV_SYSTEM_ID/$SLURM_JOB_PARTITION/versions/$version"
    cmp "$active/BUILD.json" "$scratch/install/BUILD.json"
else
    export FLEXSERV_SHARED_RESOURCE_DIR="$scratch/shared"
    export FLEXSERV_SITE_ID=TEST FLEXSERV_SYSTEM_ID=CPU SLURM_JOB_PARTITION=normal
    export SLURM_JOB_ID=12345 SLURM_JOB_NODELIST=localhost SLURMD_NODENAME=localhost
    export FLEXSERV_SITE=template HOST_TYPE=cpu NODE_HOSTNAME_DOMAIN=localhost
    mkdir -p "$scratch/shared/models" "$scratch/user"
    cp -R tests/release/qualification-site "$scratch/site"
    cp "$scratch/install/examples/packs.yaml" "$scratch/site/"
    jq -n --arg root "$scratch" --arg arch "linux_$(uname -m)" '
        {schema_version:5,sites:[{site:"TEST",systems:{CPU:{
          flexserv_shared_resource_dir:($root+"/shared"),flexserv_user_resource_dir:($root+"/user"),
          partitions:{normal:{partition_type:"dev",gpu_count_per_node:0,gpu_vendor:null,gpu_model:null,
          gpu_arch_family:null,gpu_arch_target:null,gpu_vram_gb:0,cpu_mem_gb:64,cpu_count_per_node:1,
          cpu_cores_per_cpu:8,cpu_cores_per_node:8,sys_arch:$arch,min_nodes:1,max_nodes:1,
          assoc_cores_per_node:8,assoc_gpus_per_node:0,max_job_duration_hours:0.5,
          max_nodes_per_user:null,max_jobs_per_user:null,max_submit:null,charge_rate_su_per_node_hour:0}}}}}]}' > "$scratch/catalog.yaml"
    /usr/bin/python3 "$scratch/install/install.py" --site-config "$scratch/catalog.yaml" --site TEST --system CPU --partitions normal --fcs-site "$scratch/site"
    cat > "$scratch/scontrol" <<'CTL'
#!/usr/bin/env bash
case "$2" in
    hostnames) echo localhost ;;
    job) date -u -d '+10 minutes' '+EndTime=%Y-%m-%dT%H:%M:%S' ;;
    *) exit 1 ;;
esac
CTL
    cat > "$scratch/srun" <<'SRUN'
#!/usr/bin/env bash
set -eu
while [[ "$1" == --* ]]; do shift; done
export SLURM_PROCID=0
exec "$@"
SRUN
    chmod 700 "$scratch/scontrol" "$scratch/srun"
    export PATH="$scratch:$PATH"
    active="$scratch/shared/software/flexserv/systems/CPU/normal/current"
    test -s "$active/ui/index.html"
    (cd "$active" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$scratch/before"
fi
export GATEWAY_BIND_HOST=127.0.0.1 LOCAL_PORT=18201 STARTUP_TIMEOUT_SECONDS=60
cd "$scratch/tapis"
entry=$(sed -n 's/^tapisjob_executable=//p' tapisjob.manifest)
[[ $entry == app/run_flexserv.sh && -f $entry && -x $entry ]]
launcher="$PWD/$entry"
if "$launcher" --version 0.0.0-rc9999; then exit 1; fi
for mode in default explicit; do
    mkdir "$mode"
    cd "$mode"
    args=()
    if [[ $mode == explicit ]]; then args+=(--version "$version"); fi
    "$launcher" "${args[@]}" --control-plane-only &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    for _ in {1..120}; do
        kill -0 "$pid" || { tail -n 15 flexserv-job.*/logs/*.log; exit 1; }
        if compgen -G 'flexserv-job.*/flexserv_access_info.txt' >/dev/null; then break; fi
        sleep 1
    done
    test -s flexserv-job.*/flexserv_access_info.txt
    jq -e '.packs|length==7' flexserv-job.*/runtime/packs.json
    base="http://127.0.0.1:$LOCAL_PORT"
    curl -fsS -H 'Accept: text/html' "$base/" -o page.html
    grep -Fq '"gateway":true' page.html
    for asset in "$active/ui/"{gateway-host.js,gateway-components.js,gateway-frame.js,gateway-layers.css,nsh.*.wasm}; do
        curl -fsS "$base/${asset##*/}" | cmp "$asset" -
    done
    for path in workbench workbench/; do
        [[ $(curl -sS -o /dev/null -w '%{http_code}' "$base/$path") == 404 ]]
    done
    kill -TERM "$pid"
    wait "$pid" || [[ $? == 143 ]]
    trap - EXIT
    cd ..
done
if [[ -f $scratch/before ]]; then (cd "$active" && sha256sum --quiet --check "$scratch/before"); fi
