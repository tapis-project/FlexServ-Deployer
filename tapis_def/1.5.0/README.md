# FlexServ 1.5.0 on the TACC tenant

`app.json` defines application **ID** `FlexServ-1.5.0`, version `1.5.0`.
Tapis represents the application name using `id`; there is no additional top-level
`name` field. The definition uses ZIP/BATCH with native executables and the fixed
Alpha 44 download URL, without Apptainer or an embedded inference engine.

Until the Beta transition, this URL is a rolling Alpha channel. Subsequent
verified Alpha builds refresh its ZIP and checksum without editing this App.
Each assembly retains a separate Actions run/attempt artifact for 90 days;
BUILD.json and the checksum identify its bytes and source commits. No additional
Deployer release tag is created. The alpha-44 Git tag stays at its original commit.
Beta releases never replace the Alpha assets; a published 1.5.0 Beta freezes
further automatic Alpha promotion. GitHub replaces the two assets separately;
retry a download if a checksum mismatch occurs during an update.

This directory creates no Tapis resources automatically. With a token issued for
the TACC tenant, register the definition from this directory:

```bash
curl --fail -sS -X POST https://tacc.tapis.io/v3/apps \
  -H "X-Tapis-Token: $TAPIS_TOKEN" -H 'Content-Type: application/json' \
  --data-binary @app.json
curl --fail -sS \
  -H "X-Tapis-Token: $TAPIS_TOKEN" \
  https://tacc.tapis.io/v3/apps/FlexServ-1.5.0/1.5.0
```

The caller becomes the owner; use a TACC token, not a token from the `public`
tenant. No fixed owner, access token or allocation is embedded in the definition.
See the [Tapis application contract](https://tapis.readthedocs.io/en/latest/technical/apps.html).

## First startup/shutdown check

Choose an execution system you already own/can execute on, one of its logical
queues, and your allocation. Generate a job request without submitting it:

```bash
export TAPIS_EXEC_SYSTEM_ID=your-existing-system-id
export TAPIS_LOGICAL_QUEUE=your-logical-queue
export TAPIS_ALLOCATION=your-allocation
# Example only. Use the exact IDs and paths on your cluster.
export FLEXSERV_SITE_ID=TACC FLEXSERV_SYSTEM_ID=DGX
export FLEXSERV_SITE_CONFIG_FILE=/shared/flexserv/site-config/site_config.yaml
export FLEXSERV_FCS_SITE_DIR=/shared/flexserv/fcs-site
bash prepare-job.sh > job.json
```

The generated request defaults to `--control-plane-only`, so this first check does
not install vLLM/MAX or download models. Set `TAPIS_CONTROL_PLANE_ONLY=0` to prepare
backend environments. The application itself has no forced control-plane-only
argument. This mode also skips the local vLLM host-policy generation, so use normal
startup when ready to invoke local deployment tools. Normal startup prepares the
environment but still does not download a model or launch vLLM automatically.
The alpha1 launcher reads the shared site catalog at startup. The site and
system IDs are case sensitive. Slurm supplies the partition. Gateway and FCS
must resolve the same paths. Optionally set `FLEXSERV_SITE_CONFIG_SHA256` to
pin catalog bytes. See [runtime setup](../../docs/COMPONENT_RELEASES.md).
The registered Alpha 44 URL is unchanged. Testing this branch requires
staging the new workflow ZIP separately.

`PACK_TO_LOAD` defaults to `tapis-pack.zip;vllm-pack.zip`. Each
filename selects an asset from the bundle's `pack-tag.txt`; absolute or `./`
paths select local ZIPs instead. Export a quoted semicolon-separated value before
`prepare-job.sh` to include a job override. Updating an existing Tapis App to add
this declared environment variable is an operator action; this repository does
not update tenant resources automatically.

`FLEXSERV_RUNTIME_ROOT` defaults to `HOST_EVAL($SCRATCH)/flexserv` for persistent
state/checkpoints reusable across jobs. Export it before `prepare-job.sh` to
override that location. It is separate from per-job `runtime/<run-id>` and
`FLEXSERV_VENV_ROOT`. This declares a future state location; existing storage and
tool resource permissions are not automatically migrated or expanded.

Submit or inspect this file manually using the TACC Jobs API. Set
`TAPIS_ENABLE_HTTPS=1` to include `--enable-https`. Without that argument the
Gateway exposes HTTP. HTTPS requires TAP certificate/key files; missing TAP
functions still allow HTTP startup using a secure random token and the launcher's
login-port selection. Successful public forwarding requires the site's SSH
`GatewayPorts` policy to permit the requested remote bind.

**Gateway/FCS communication always uses job-scoped mutual TLS**, independent of
the external protocol. A missing/invalid internal identity prevents readiness.
`TAPIS_TRUST_REMOTE_CODE=1` only adds an argument that exports
`FLEXSERV_TRUST_REMOTE_CODE=true`; no backend behavior changes in this release.

The access file and launcher logs stay in the job directory. Gateway logs
and reports are under the selected user root in `runs/<run>/logs` and
`artifacts/<run>/reports`. Stop the job through Tapis or Slurm.
