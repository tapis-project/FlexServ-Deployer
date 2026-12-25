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
    case $(uname -m) in
        aarch64) arch=arm64 ;;
        x86_64) arch=amd64 ;;
        *) exit 2 ;;
    esac
    export FLEXSERV_SITE_CONFIG_FILE="$scratch/TEST_site.yaml"
    export FLEXSERV_SITE_OVERRIDES_FILE="$scratch/TEST_override.yaml"
    cp tests/release/qualification-site/TEST_override.yaml "$FLEXSERV_SITE_OVERRIDES_FILE"
    sed -e "s|TEST_ROOT|$scratch|g" -e "s/TEST_ARCH/linux_$(uname -m)/" \
        tests/release/qualification-site/TEST_site.yaml > "$FLEXSERV_SITE_CONFIG_FILE"
    cp "$FLEXSERV_SITE_CONFIG_FILE" "$scratch/unapproved.yaml"
    # Review a test-only site with the release key pinned in the fixture.
    fcs="$scratch/install/bin/flexserv-fcs-linux-$arch"
    "$fcs" site approve --site "$FLEXSERV_SITE_CONFIG_FILE" --yes "$scratch/install/packs/"*.zip
    # Isolate discovery and dependency failures before requiring the full inventory.
    selected=()
    for key in model backend tapis; do
        selected+=("$scratch/install/packs/$key-pack.zip")
        "$fcs" site validate --site "$FLEXSERV_SITE_CONFIG_FILE" "${selected[@]}" --format json |
            jq -e --argjson count "${#selected[@]}" '.packs | length==$count' >/dev/null
    done
    "$fcs" site validate --site "$FLEXSERV_SITE_CONFIG_FILE" "$scratch/install/packs/"*.zip
    sha256sum "$FLEXSERV_SITE_CONFIG_FILE" "$FLEXSERV_SITE_OVERRIDES_FILE" > "$scratch/site.sha256"
    installer=(/usr/bin/python3 "$scratch/install/install.py" --site-config "$FLEXSERV_SITE_CONFIG_FILE"
        --site-overrides "$FLEXSERV_SITE_OVERRIDES_FILE" --site TEST --system CPU --partitions normal)
    "${installer[@]}"
    "${installer[@]}" > "$scratch/reinstall.log"
    replacement=$(sed -n 's|^normal: .*/||p' "$scratch/reinstall.log")
    [[ $replacement =~ ^[0-9a-f]{32}$ ]]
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
    # Model TAP certificate delivery locally. The private key stays in the disposable home.
    export HOME="$scratch/home" TAP_FUNCTIONS="$scratch/tap_functions"
    mkdir -p "$HOME/.tap"
    touch "$TAP_FUNCTIONS"
    openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=localhost \
        -addext 'subjectAltName=IP:127.0.0.1' -keyout "$scratch/key.pem" -out "$scratch/cert.pem" 2>/dev/null
    printf '%s\n' "$scratch/cert.pem" > "$HOME/.tap/.$SLURM_JOB_ID"
    export FLEXSERV_KEYFILE="$scratch/key.pem" CURL_CA_BUNDLE="$scratch/cert.pem"
    active="$scratch/shared/software/flexserv/systems/CPU/normal/current"
    test -s "$active/ui/index.html"
    original=$(realpath -e "$active")
    (cd "$active" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$scratch/before"
fi
export GATEWAY_BIND_HOST=127.0.0.1 LOCAL_PORT=18201 STARTUP_TIMEOUT_SECONDS=60
cd "$scratch/tapis"
entry=$(sed -n 's/^tapisjob_executable=//p' tapisjob.manifest)
[[ $entry == app/run_flexserv.sh && -f $entry && -x $entry ]]
launcher="$PWD/$entry"
if "$launcher" --version 0.0.0-rc9999; then exit 1; fi
modes=(default explicit)
if [[ ${1:-} == --cluster ]]; then modes=(explicit); fi
for mode in "${modes[@]}"; do
    mkdir "$mode"
    cd "$mode"
    args=()
    if [[ ${1:-} != --cluster ]]; then
        unset FLEXSERV_ADDITIONAL_PACK_IDS
        if [[ $mode == explicit ]]; then
            export FLEXSERV_ADDITIONAL_PACK_IDS=edu.example.analysis
        fi
    fi
    if [[ $mode == explicit ]]; then args+=(--version "$version"); fi
    pinned=$(realpath -e "$active")
    if [[ ${1:-} == --cluster && ${FLEXSERV_PREPARE_BACKENDS:-0} == 1 ]]; then
        : "${FLEXSERV_ACCELERATOR_BACKEND:?Set the selected accelerator backend}"
    else
        args+=(--control-plane-only)
    fi
    "$launcher" "${args[@]}" &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    for _ in {1..120}; do
        kill -0 "$pid" || { tail -n 15 flexserv-job.*/logs/*.log; exit 1; }
        if compgen -G 'flexserv-job.*/flexserv_access_info.txt' >/dev/null; then break; fi
        sleep 1
    done
    test -s flexserv-job.*/flexserv_access_info.txt
    [[ $(stat -c %a flexserv-job.*/flexserv_access_info.txt) == 600 ]]
    grep -q '^FlexServ admin secret: .' flexserv-job.*/flexserv_access_info.txt
    jq -e '.packs|length==6' flexserv-job.*/runtime/packs.json
    if [[ $mode == default ]]; then
        "${installer[@]}" --activate "$version" --build-id "$replacement"
        [[ $pinned != "$(realpath -e "$active")" ]]
    fi
    [[ $(realpath -e flexserv-job.*/scripts) == "$pinned/scripts" ]]
    ranks=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)
    [[ $(grep -Fc " home=$pinned snapshot=" flexserv-job.*/logs/fcs.log) -eq $ranks ]]
    [[ $(sed -n 's/^rank=.* snapshot=//p' flexserv-job.*/logs/fcs.log | sort -u | wc -l) -eq 1 ]]
    [[ -z $(find flexserv-job.* -name 'resources.yaml' -o -name 'policy.yaml' -o -name 'site_config.yaml' -o -name 'packs.yaml') ]]
    base="https://127.0.0.1:$LOCAL_PORT"
    if [[ -n ${FLEXSERV_ADDITIONAL_PACK_IDS:-} ]]; then
        test -d flexserv-job.*/runtime/pack-inbox
    fi
    curl -fsS -H 'Accept: text/html' "$base/" -o page.html
    grep -Fq '"gateway":true' page.html
    grep -Fq "data-version=\"$version\"" page.html
    for asset in "$pinned/ui/"{gateway-host.js,gateway-components.js,gateway-frame.js,gateway-layers.css,nsh.*.wasm}; do
        curl -fsS "$base/${asset##*/}" | cmp "$asset" -
    done
    kill -TERM "$pid"
    wait "$pid" || [[ $? == 143 ]]
    trap - EXIT
    cd ..
done
if [[ -f $scratch/before ]]; then
    sha256sum --quiet --check "$scratch/site.sha256"
    (cd "$original" && sha256sum --quiet --check "$scratch/before")
    # Only the disposable test site is modified. No real cluster uses this path.
    cp "$scratch/unapproved.yaml" "$FLEXSERV_SITE_CONFIG_FILE"
    mkdir denied
    cd denied
    if timeout 30 "$launcher" --version "$version" --control-plane-only; then
        echo 'Started after withdrawal of all pack approvals' >&2
        exit 1
    else
        status=$?
        [[ $status != 124 && $status != 137 ]]
    fi
    if compgen -G 'flexserv-job.*/flexserv_access_info.txt'; then exit 1; fi
    if compgen -G 'flexserv-job.*/runtime/packs.json'; then exit 1; fi

fi
