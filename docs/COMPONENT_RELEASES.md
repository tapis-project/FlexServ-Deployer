# Release and install FlexServ 2

## Build and publish

Use one fresh version for Gateway, FCS, the portable official packs and Deployer.
Publish the first three from the reviewed tapis-project repositories before
assembling a release. Existing tags stay immutable.
In Actions choose **Release site installation and Tapis bundles**, select
`v2/release-2.0.0`, and enter the same bare version, for example `2.0.0-rc1`.
The workflow reads the exact corresponding `v2.0.0-rc1` releases with the
read-only `FLEXSERV_SOURCE_TOKEN`. It checks branch ancestry, asset sizes,
GitHub digests, release inventories, versions, binary architectures, UI and
signed pack inventories. The payload's `BUILD.json` records the four release
commits, build runs, target architectures, UI revision, component asset hashes,
publisher key references, pack IDs, versions, manifest hashes and permission
requests. The external `release.json` binds that evidence to both final ZIP hashes.

Gateway supplies the complete FlexServ-UI application in `flexserv-ui.zip`.
Assembly verifies the matching version, UI commit, connected page, scripts,
stylesheet and Native Shell runtime. The installer verifies the archive again
and extracts it into the selected build's `ui/` directory. The launcher sets
`GATEWAY_UI_DIR` to that directory and Gateway serves the application at `/`.
All six packs use the same signed namespace ZIP format. UI pack metadata
is covered by the manifest's `files` hashes and stays in its pack archive.

Select `run_integration_tests` to test a build-only or prerelease candidate
on both architectures using simulated Slurm.

The default run produces a downloadable `candidate` containing two ZIPs,
`release.json` and `release-assets.sha256`. Check `publish_release` to create
the immutable tag. Supply a successful first-attempt build-only run ID from
the same workflow, version and commit to promote its exact files, or leave
`source_run_id` empty for a fresh build. Dispatch a new run for retries.
To resume a partial upload, select the original build-only run. Existing assets
must match before missing files can be uploaded. Published corrections require
a new synchronized version. The 1.5 channel is unchanged.

For a local build, run [the offline rehearsal](V2_TESTING.md#rehearse-with-local-inputs)
with staged component assets. It exercises the same checks and produces
both ZIPs without publishing.

Stable publication tests both ZIPs together on native GitHub Linux amd64 and
arm64 runners with simulated Slurm. A stable override requires both
`skip_integration_tests` and a nonblank `skip_reason`. Release notes record
the requester and reason. Integrity verification always runs. Prereleases
can publish without integration tests.

The separate integration workflow accepts a candidate run ID. Only select
`real_cluster` for a trusted Linux runner labelled `slurm` in an existing
allocation with shared RUNNER_TEMP, the matching release installed, and
site variables set. Protect the `slurm-qualification` environment with site
reviewers before registering that runner. This optional test starts real
services and uses the existing allocation. It never gates publication.

## Prepare a site

Use Linux with Python 3.9 or later, PyYAML, cryptography, Bash, unzip, jq,
flock and GNU core utilities. The shared filesystem must support advisory
locks, atomic replacement of a symlink within one directory and directory
fsync. Verify those properties on the actual filesystem before rollout.
Only administrators should have write access to the shared installation tree,
its parent, the site files and their parent directories.

Obtain the release record and checksums through a trusted channel. Keep the
script-only Tapis ZIP separate. Prepare a v6 site file and optional overrides
file as described by FlexServ-Site-Configs. Use a literal absolute shared
root, a distinct per-user root and a full Linux partition profile. Provide
the public model pool under the shared root. Keep both YAML files outside
the installer and installation tree at stable paths readable on every node.

```bash
sha256sum --check --strict release-assets.sha256
unzip FlexServ-install.zip -d installer
cd installer
export FLEXSERV_SITE_ID=Example FLEXSERV_SYSTEM_ID=Cluster SLURM_JOB_PARTITION=debug
export FLEXSERV_SITE_CONFIG_FILE=/shared/config/Example_site.yaml
export FLEXSERV_SITE_OVERRIDES_FILE=/shared/config/Example_override.yaml
site=(--site-config "$FLEXSERV_SITE_CONFIG_FILE" --site "$FLEXSERV_SITE_ID"
      --system "$FLEXSERV_SYSTEM_ID" --partitions debug,normal
      --site-overrides "$FLEXSERV_SITE_OVERRIDES_FILE")
```

For sites without overrides, omit the override export and the
`--site-overrides` argument. For a site with one partition, supply only
that partition. The partition environment variable selects the context for
administrative inspection. The installer always uses the explicit list.

### Review pack approvals

First verify the expected publisher key independently and configure it in
`site.pack_trust.trusted_publishers`. On a compatible administrative host
with the matching FCS CLI, preview the requested grants for all six local
archives. Use the confirmation command only after review.

```bash
fcs site approve --site "$FLEXSERV_SITE_CONFIG_FILE" packs/*.zip
fcs site approve --site "$FLEXSERV_SITE_CONFIG_FILE" --yes packs/*.zip
fcs site validate --site "$FLEXSERV_SITE_CONFIG_FILE" packs/*.zip
```

Repeat validation for each selected partition. In the default digest mode,
only new or changed signed inventories need approval. Keep both approvals
to allow rollback between releases with the same pack version and different
signed manifest digests. In publisher mode, explicitly grant namespaces
and permission ceilings. An existing exact pin for an ID takes precedence.
The installer verifies the official inventory and site permissions separately
and leaves both site files untouched.

For each build the installer extracts the argument specifications from the
verified backend ZIP. It requires one signed version per engine. The launcher
passes a link to the administrator's catalog with sibling files
`program-specs/vllm.json` and `program-specs/sglang.json`. An activation or
rollback selects that build's parser snapshots together with its packs.

### Install and recover offline

```bash
python3 install.py "${site[@]}"
# Make an installed version the default, including a rollback.
python3 install.py "${site[@]}" --activate 2.0.0-rc1
# Replace a version with a previously staged build on compatible targets.
python3 install.py "${site[@]}" --activate 2.0.0-rc1 --build-id "$BUILD_ID"
```

Installation needs no network, scheduler, target binaries running on the
login node or GPU. Builds live under
`software/flexserv/installations/<version>/<build_id>`. Partitions of the
same architecture share a build. The installer prints each physical path.

| Action | Version selection | Default selection |
| --- | --- | --- |
| First install | New build | New build |
| New version | New build | Unchanged |
| Same-version reinstall | Unchanged | Unchanged |
| Activate with a build ID | Selected build | Follows the replaced build only when previously selected, or with `--make-default` |

Writers hold an exclusive lock and journal the previous snapshot. A single
`.active` symlink selects the entire launcher and systems tree. Launchers
take a shared lock, reject a pending journal and resolve a physical build
once. On an interrupted activation, rerun the same installer command. The
first retry restores the old snapshot, removes unselected staging and exits
nonzero for review. If recovery fails, preserve `.journal`, `.snapshots`
and all installations for manual inspection. Never bypass the lock or
delete the journal to force startup. Following successful recovery, rerun
the intended operation. Keep old builds while jobs are using them.

## Launch an installed job

Set `FLEXSERV_SHARED_RESOURCE_DIR`, `FLEXSERV_SITE_ID` and
`FLEXSERV_SYSTEM_ID` through the execution system or site module. Point
Tapis at `Tapis-FlexServ.zip`. For a manual check inside an existing Slurm
allocation, work in a private directory shared by the allocated nodes.

```bash
unzip Tapis-FlexServ.zip
./app/run_flexserv.sh --control-plane-only
# In a separate run, request a version with backend preparation enabled.
FLEXSERV_PREPARE_BACKENDS=1 FLEXSERV_ACCELERATOR_BACKEND=cuda \
    ./app/run_flexserv.sh --version 2.0.0-rc1
```

The Tapis manifest calls `app/run_flexserv.sh`, which executes
`$FLEXSERV_SHARED_RESOURCE_DIR/software/flexserv/bin/flexserv-launch`.
The CLI version takes precedence over `FLEXSERV_VERSION` and the partition
default. The launcher passes one physical `FLEXSERV_HOME` to all ranks.
Each host checks its architecture and libraries. Gateway and FCS compare
the site selection and digests, including absence of overrides. FCS prepares
the signed local archives and the launcher checks the resulting pins and
archive hashes against `BUILD.json` before starting services.

For GPU preparation, provide the approved devices and a vLLM environment
under `software/vllm/systems/<system>/<partition>/current/venv`. Control-plane
startup is the default. The backend switch supplies rank-local context and
does not start inference by itself. Credentials and job files stay private.
The [2.0 app](../tapis_def/2.0.0/README.md) requires a public TLS certificate by
default. The URL, token and admin secret go into
`flexserv-job.*/flexserv_access_info.txt` with mode 0600. Keep the file out of
logs and archives. Startup packs stay pinned for the lifetime of the instance.
Changes to site approval affect the next launch.

See [Testing the v2 bundles](V2_TESTING.md) for developer checks and
qualification evidence.

### Add a signed pack to a running job

Opt in when starting the job. List the intended additional pack IDs separated
by commas. Leave the value unset to disable installation for the job.

```bash
export FLEXSERV_ADDITIONAL_PACK_IDS=edu.example.analysis,org.example.reports
./app/run_flexserv.sh --control-plane-only
```

Each ID adds a caller grant for tools under that namespace, such as
`edu.example.analysis.*`. Use narrow IDs. Broad wildcards, duplicates,
overlapping prefixes and the startup and built-in namespaces are rejected.
The combined startup and requested list is limited to 16 IDs. These grants
determine which later tools the job caller can see and invoke. The site's
frozen approvals, permission ceilings and signature checks independently
determine which packs can load. Review required approvals before launch.

The launcher prints a private `flexserv-job.*/runtime/pack-inbox` path.
Write a signed archive with a temporary suffix there and rename it to
`.zip` when complete. Gateway checks the archive against the
original site snapshot and startup packs. Every FCS rank uses its own
private store. Check the authenticated `GET /api/packs/status` endpoint
for rank confirmation. Leave the official installation untouched.

Administrators can also upload the signed ZIP from **Packs** in FlexServ-UI.
Expand a pack added during the job and choose **Reload** to reverify that ZIP
on every rank. To replace it, remove any dependent packs first, choose
**Withdraw** and wait for all ranks to confirm removal. Install the new ZIP
only if the job's original approvals permit it. Deleting a watched file
alone leaves the installed release active.
