#!/usr/bin/env bash
# Run the ZIP on a Linux runner. Only the scheduler and the cluster data are fixtures.
set -Eeuo pipefail
umask 077
scratch=$(mktemp -d "$RUNNER_TEMP/slurm-test.XXXXXXXX")
export FLEXSERV_JOB_DIR="$scratch/bundle" FLEXSERV_SITE_CONFIG_FILE="$scratch/catalog.yaml"
export FLEXSERV_FCS_SITE_DIR="$PWD/tests/release/qualification-site"
export FLEXSERV_SITE_ID=TEST FLEXSERV_SYSTEM_ID=CPU SLURM_JOB_PARTITION=normal
export SLURM_JOB_ID=12345 SLURM_JOB_NODELIST=localhost SLURMD_NODENAME=localhost
export FLEXSERV_PREPARE_BACKENDS=0 FLEXSERV_SITE=template HOST_TYPE=cpu
export NODE_HOSTNAME_DOMAIN=localhost GATEWAY_BIND_HOST=127.0.0.1 LOCAL_PORT=18201 STARTUP_TIMEOUT_SECONDS=45
export PACK_TO_LOAD="$PWD/downloaded/pack/tapis-pack.zip;$PWD/downloaded/pack/vllm-pack.zip"
mkdir -p "$scratch/shared/models" "$scratch/user"
jq -n --arg root "$scratch" '{schema_version:4,sites:[{site:"TEST",systems:{CPU:{
    flexserv_shared_resource_dir:($root+"/shared"),flexserv_user_resource_dir:($root+"/user"),
    partitions:["normal"]}}}]}' > "$FLEXSERV_SITE_CONFIG_FILE"
unzip -q dist/Tapis-FlexServ.zip -d "$FLEXSERV_JOB_DIR"
cd "$FLEXSERV_JOB_DIR"
source scripts/install.sh
source scripts/launch-flexserv.sh
source scripts/site/template.sh
source scripts/flexserv.env
scontrol() {
    case "$2" in
        hostnames) echo localhost ;;
        job) date -u -d '+10 minutes' '+EndTime=%Y-%m-%dT%H:%M:%S' ;;
        *) return 1 ;;
    esac
}
cat > "$scratch/srun" <<'SRUN'
#!/usr/bin/env bash
set -eu
while [[ "$1" == --* ]]; do shift; done
export SLURM_PROCID=0
exec "$@"
SRUN
chmod 700 "$scratch/srun"
export PATH="$scratch:$PATH"
TUNNEL_PIDS=()
trap cleanup_flexserv EXIT
install_flexserv
[[ "$FLEXSERV_USER_ROOT" == "$scratch/user" && "$PUB_MODEL_REPO" == "$scratch/shared/models" ]]
# Exercise the released host policy generator separately, without installing GPU software.
mkdir -p "$FLEXSERV_VLLM_VENV_PATH"
FLEXSERV_ACCELERATOR_BACKEND=cuda FLEXSERV_GPU_DEVICES=0 prepare_rank_site \
    "$FLEXSERV_USER_ROOT/config-check" "$FLEXSERV_JOB_SITE" "$(jq -c .packs runtime/packs.json)"
jq -e '.deployment.deployment_profiles.local_vllm |
       .existing_venv_read_only and .bind=="127.0.0.1"' "$FLEXSERV_USER_ROOT/config-check/resources.yaml"
concrete_setup_random_token
echo "::add-mask::$RAND_TOKEN"
trap 'tail -n 20 logs/gateway-startup.log logs/fcs.log 2>/dev/null || true' ERR
launch_flexserv
jq -e '.phase=="ready"' "$FLEXSERV_RUNTIME/ready.json"
kill -0 "$GATEWAY_PID" "$SRUN_PID"
[[ ! -e "$FLEXSERV_USER_ROOT/config/tls/$FLEXSERV_RUN_ID/tls/$FLEXSERV_RUN_ID" ]]
echo 'Signed FCS rank registered with the Gateway.'
