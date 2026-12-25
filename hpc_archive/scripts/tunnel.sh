#!/usr/bin/env bash
# The selected site owns access preparation; no per-site dispatch is repeated here.
prepare_site_access() {
    concrete_setup_environment
    concrete_setup_random_token
    concrete_setup_login_port
    concrete_setup_cert_tls
    PROTOCOL=http
    if [[ -n "${TLS_CERT:-}" && -n "${TLS_KEY:-}" ]]; then PROTOCOL=https; fi
    export PROTOCOL
}
setup_tunnel() {
    concrete_setup_reverse_tunnels
    concrete_setup_access_url
}
publish_access_info() {
    # Publish only the completed file. Replace a stale link without following it.
    local pending
    pending=$(mktemp "$FLEXSERV_JOB_DIR/.access.XXXXXXXX") || return 1
    if ! printf 'FlexServ URL: %s\nFlexServ token: %s\nFlexServ admin secret: %s\n' \
            "${FLEXSERV_ACCESS_URL:?}" "${RAND_TOKEN:?}" "${FLEXSERV_ADMIN_SECRET:?}" > "$pending" ||
       ! chmod 600 "$pending" || ! mv -fT -- "$pending" "$FLEXSERV_JOB_DIR/flexserv_access_info.txt"; then
        rm -f -- "$pending"
        return 1
    fi
    printf 'FlexServ URL: %s\nAccess credentials: %s/flexserv_access_info.txt\n' "$FLEXSERV_ACCESS_URL" "$FLEXSERV_JOB_DIR"
}
