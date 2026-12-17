# Release and install FlexServ 2

## Build and publish

Publish the Gateway, FCS and official packs first in the tapis-project repositories.
In Actions choose **Release site installation and Tapis bundles**, select
`feature/vscode_ui`, and enter the same bare version, for example `2.0.0-alpha2`.
The workflow reads the exact corresponding `v2.0.0-alpha2` releases with the
read-only `FLEXSERV_SOURCE_TOKEN`. It checks branch ancestry, asset sizes,
GitHub digests, release inventories, versions, binary architectures, UI and
signed pack permissions. The payload's `BUILD.json` records the four release commits and
the FlexServ-UI revision. Gateway serves the connected UI from the installed
`ui/` directory at `/`. Signed pack contents stay in their archives.

Select `run_integration_tests` to test a build-only or prerelease candidate
on both architectures using simulated Slurm.

The default run produces a downloadable `candidate` containing two ZIPs,
`release.json` and `release-assets.sha256`. Check `publish_release` to create
the immutable tag. Supply a successful first-attempt build-only run ID from
the same workflow, version and commit to promote its exact files, or leave
`source_run_id` empty for a fresh build. Dispatch a new run for retries.
Published corrections require a new synchronized version. The 1.5 channel
is unchanged. The older local assembly script targets the legacy asset format.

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

## Offline installation

Use Linux, Python 3.9 or later with PyYAML and cryptography, Bash, unzip,
jq and GNU core utilities. Verify the downloaded files against the release
checksums before extraction. Keep the v5 site catalog and FCS configuration
in stable administrator-managed locations on shared storage. The FCS site
directory must contain `site_config.yaml`, `connections.yaml` and `packs.yaml`.
Keep optional `resources.yaml` and `policy.yaml` there as well.

On initial setup, review the publisher key, allowed pack identities and
permission ceilings in `examples/packs.yaml` against the site's trust policy.
Place the approved copy in the FCS directory. Each build gets fresh inventory
digests and numeric pack versions. Changes to publisher, identity or grants
require explicit site review. Never replace the site directory on upgrade.

```bash
sha256sum --check release-assets.sha256
unzip FlexServ-install.zip -d installer
cd installer
site=(--site-config /shared/config/catalog.yaml --site TACC --system Vista
      --fcs-site /shared/config/fcs --partitions gh,gh-dev)
python3 install.py "${site[@]}"
```

The installer reads the shared root and architecture from the catalog. It
does not call Slurm, execute target binaries or require compute time. All
named partitions must validate before any selection changes. The first
successful install becomes the default per partition. New versions are
selectable immediately. A same-version reinstall stages a fresh build ID
printed by the installer. Keep old directories while jobs are using them.

```bash
# Set the default or roll back to a previous installed version.
python3 install.py "${site[@]}" --activate 2.0.0
# Select an approved replacement build for an already installed version.
python3 install.py "${site[@]}" --activate 2.0.0 --build-id "$BUILD_ID"
```

A replacement of the active version also updates the default. For another
version, add `--make-default` to switch the default too. Select only partitions
compatible with the given build ID. Each selection link is atomically replaced.
An interrupted machine or storage failure may require reviewing links across
partitions before retrying.

## Tapis jobs

Configure `FLEXSERV_SHARED_RESOURCE_DIR`, `FLEXSERV_SITE_ID` and
`FLEXSERV_SYSTEM_ID` in the execution system or a site environment module.
Point the Tapis ZIP runtime at `Tapis-FlexServ.zip`. Following the
[Tapis shell script example](https://github.com/tapis-project/application-repository/tree/main/shell-script/zip_build),
the archive contains a root-level `tapisjob.manifest` with
`tapisjob_executable=app/run_flexserv.sh` and the executable launcher at that path.
The 1.5 app definition is separate.

For a manual check inside an existing Slurm allocation, extract the ZIP into
a private job working directory shared by all ranks and run the launcher there.

```bash
bash app/run_flexserv.sh
# Or select a version explicitly
bash app/run_flexserv.sh --version 2.0.0
```

Alternatively set `FLEXSERV_VERSION`. CLI selection takes precedence. No build
ID is accepted from jobs. The launcher resolves one installed directory as
`FLEXSERV_HOME` and all ranks inherit it. The Gateway and FCS load the same
runtime catalog. Keep a shared models directory and provision required backend
environments before launch. All approved packs load from local ZIPs. Credentials,
logs and temporary files stay in a private job directory.
