#!/usr/bin/env bash
select_arch() {
    case "$(uname -m)" in
        x86_64|amd64|x64) ARCH=amd64 ;;
        aarch64|arm64) ARCH=arm64 ;;
        *) echo 'Only Linux x86_64 and aarch64 are supported.' >&2; return 1 ;;
    esac
    [[ $(uname -s) == Linux ]] || { echo 'Linux is required.' >&2; return 1; }
    export ARCH
}
prepare_selected_packs() (
    # The FCS snapshots and validates every ZIP before publishing a manifest.
    set -e
    local root=$FLEXSERV_JOB_DIR tag selection cache="$FLEXSERV_JOB_DIR/runtime/packs"
    tag=$(cat "$root/pack-tag.txt")
    selection=${PACK_TO_LOAD-'tapis-pack.zip;vllm-pack.zip'}
    no_link_path "$root" runtime && no_link_path "$root" runtime/packs || {
        echo 'Pack cache cannot be a symbolic link.' >&2; exit 1;
    }
    mkdir -p "$cache"; chmod 700 "$cache"
    FLEXSERV_PACK_SELECTION_SCRATCH=$(mktemp -d "$root/tmp/pack-select.XXXXXX")
    trap 'rm -rf -- "$FLEXSERV_PACK_SELECTION_SCRATCH"' EXIT
    jq -n --arg tag "$tag" --arg selection "$selection" --arg cache "$cache" '
        ($selection|split(";")) as $items |
        if (($items|length)==0 or ($items|length)>16 or any($items[]; .=="" or test("[\\r\\n]")))
        then error("Invalid PACK_TO_LOAD selection")
        else {release_tag:$tag,selections:$items,output_dir:$cache} end' > "$FLEXSERV_PACK_SELECTION_SCRATCH/request.json"
    chmod 600 "$FLEXSERV_PACK_SELECTION_SCRATCH/request.json"
    "$FCS_BIN" pack prepare "$FLEXSERV_PACK_SELECTION_SCRATCH/request.json" --site "${FLEXSERV_SITE_CONFIG_FILE:?Missing v6 site file}" > "$FLEXSERV_PACK_SELECTION_SCRATCH/packs.json"
    jq -e --arg prefix "$cache/" --arg tag "$tag" '
        .release_tag==$tag and (.packs|type)=="array" and (.packs|length)>0 and (.packs|length)<=16 and
        all(.packs[]; (.name|type)=="string" and (.name|length)>0 and
            (.source=="github" or .source=="local") and (.path|type)=="string" and (.path|startswith($prefix)) and
            (.pin.id|type)=="string" and (.pin.version|type)=="string" and
            .pin.sha256==.checksums_sha256 and (.pin.publisher_pub|test("^[A-Za-z0-9_-]{43}$")) and
            (.checksums_sha256|type)=="string" and (.checksums_sha256|test("^[a-f0-9]{64}$")) and
            (.zip_sha256|type)=="string" and (.zip_sha256|test("^[a-f0-9]{64}$"))) and
        (.visible_tools|type)=="array" and all(.visible_tools[]; type=="string")' "$FLEXSERV_PACK_SELECTION_SCRATCH/packs.json" >/dev/null || {
        echo 'Invalid prepared Pack manifest.' >&2; exit 1;
    }
    chmod 600 "$FLEXSERV_PACK_SELECTION_SCRATCH/packs.json"
    mv "$FLEXSERV_PACK_SELECTION_SCRATCH/packs.json" "$root/runtime/packs.json"
)
