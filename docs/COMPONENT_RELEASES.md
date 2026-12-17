# Tapis bundle for feature/vscode_ui

Dispatch `publish-flexserv-bundle.yml` on `feature/vscode_ui`. The defaults select
`gateway-2.0.0-alpha1`, `fcs-2.0.0-alpha1` and `pack-v2.0.0-alpha1` from the
three tapis-project repositories. Push runs validate the branch. Manual runs
upload the ZIP, checksum and lint reports for 90 days without updating Alpha 44.

The downloader checks release ancestry, GitHub asset digests and the full
release inventories. BUILD.json records the component commits and asset hashes.
The ZIP includes both Linux architectures, AMD companions and the Workbench.
Jobs fetch the selected archives from the tag in pack-tag.txt at startup.

The bundled site/packs.yaml pins the TACC Ed25519 public key and the exact
pack.yaml hashes of the seven signed archives. Review these pins and permission
ceilings when updating the Pack release. CI runs the released amd64 FCS against
each archive and all seven together. The resource and connection fixtures under
tests/release/qualification-site come from FlexServ-FCS-Pack at ff02a9f.
They are used for offline checks only.

## Runtime setup

Use the same absolute paths on every node. Set `FLEXSERV_SITE_CONFIG_FILE`
to the cluster catalog. Alpha1 supports schema 4 and 5 with two resource
roots and partitions per system. The catalog at FlexServ-Site-Configs
commit `a2adc74` uses this layout. Set `FLEXSERV_SITE_ID` and
`FLEXSERV_SYSTEM_ID` to exact catalog keys. Slurm selects the partition.
An optional `FLEXSERV_SITE_CONFIG_SHA256` pins the file. Both binaries
must agree on the resolved configuration. The public model pool must exist
and the user root must be private and owned by the job account.

Set `FLEXSERV_FCS_SITE_DIR` to the host policy directory, defaulting to the
extracted `site/`. Supply FCS resource sets in `site_config.yaml` and
connections in `connections.yaml`. These are separate from the cluster
catalog. Provide `policy.yaml` for the permitted agent roles and
`resources.yaml` for site resources as needed. If the site supplies resources.yaml, its resources take precedence.
Otherwise backend preparation generates rank-specific deployment resources
using a loopback health endpoint and the preinstalled, read-only site vLLM
environment. The site's programs must include python and uv mapped to the
catalog venv interpreter and the user's uv executable. Supply matching
deployment_health connection rules and workflow policy for deployment calls. The verified bundle supplies `packs.yaml`.
The default PACK_TO_LOAD is `tapis-pack.zip;vllm-pack.zip`.

Ranks listen on `FLEXSERV_FCS_PORT` (default 18200). Gateway registration
uses `FLEXSERV_FAE_HOST` (default first allocated node) on a dynamic port.
Allow these internal connections across allocated nodes. The workflow runs
the released binaries with a single simulated Slurm rank and checks
registration and TLS cleanup. Test multi-node network access and GPU
provisioning on the target cluster.
