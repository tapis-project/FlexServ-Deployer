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

Supply the cluster's site_config.yaml and connections.yaml in the extracted
site directory before pack preparation. The site must define the resources
and connections referenced by the selected packs. The default PACK_TO_LOAD
is tapis-pack.zip;vllm-pack.zip. A successful assembly verifies the release
inputs and pack trust. Slurm startup still needs a separate on-cluster test.
