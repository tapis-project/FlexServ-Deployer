# Testing the v2 bundles

Run the local suite from the Deployer root with Python 3.9+, PyYAML,
cryptography, jsonschema, jq and Bash installed.

```bash
python3 -m unittest discover -s tests/release -p 'test_*.py'
actionlint .github/workflows/*.yml
```

The offline tests use temporary shared roots, synthetic ELF headers for
both architectures and six archives signed with an ephemeral test key.
They block external processes during installation. The tests cover staging,
replacement, rollback, exact and publisher approvals, signature and inventory
failures, a reader blocked during activation, a simulated crash and recovery.
They also exercise paired assembly. No scheduler is required.

## Rehearse with local inputs

Place one complete set of component assets in each of `gateway/`, `fcs/`
and `pack/` under an inputs directory. Each directory needs the same file
layout used by its component release, including `release.json` with
repository, version, commit and run ID and `release-assets.sha256` covering
every other asset. For components built locally set the run field to
`local` in the rehearsal input. Published components require a numeric
Actions run ID. Include the matching `flexserv-ui.zip` from Gateway in
`gateway/`, alongside both Linux Gateway binaries. Place the FCS binaries
and AMD libraries in `fcs/`. The `pack/` directory needs the six signed
namespace ZIPs, `pack-source.json` and the individual ZIP checksums.
Keep the publisher name and pack IDs consistent
with the official inventory. Use the corresponding base64url Ed25519 public
key for locally signed fixtures. Keep signing secrets outside Deployer.

```bash
python3 scripts/rehearse_site_bundle.py --inputs "$INPUTS" \
    --version "$VERSION" --publisher-key "$TEST_PUBLIC_KEY" --output "$OUTPUT"
```

The output directory must be empty. The command exercises the shared
assembly and archive comparison code, producing `FlexServ-install.zip`,
`Tapis-FlexServ.zip` and `rehearsal.json`. Local inputs supply no independent
GitHub provenance. The rehearsal marker prevents promotion. The production
workflow always downloads matching published tags and verifies the GitHub
asset digests and release inventories before assembly or promotion.

## Qualify a candidate

Use the [release workflow](COMPONENT_RELEASES.md) for a real candidate.
The integration workflow runs the installer and script-only ZIP on Linux
amd64 and arm64. It generates a test-only v6 site from
`tests/release/qualification-site/TEST_site.yaml`, verifies the known release
key, confirms approvals in that temporary site and injects a simulated
scheduler. It uses a temporary local certificate for the public HTTPS endpoint.
It validates the model alone, then adds the backend pack and Tapis
before checking the full set. It checks the launcher, the six local
packs, the optional job-local inbox,
a same-version selection change while a job is live, the next explicit
launch and denial after withdrawal. The release ZIPs and site files remain
separate. It checks the version and connection marker on Gateway's root
page and compares served JavaScript, CSS and WebAssembly bytes with the
selected FlexServ-UI installation. Only temporary fixtures are edited for
denial tests.

Run a separate opt-in cluster check on an existing allocation only after
the operator approves it. The runner must have a private shared working
directory and the exact build installed. It selects that version explicitly
and leaves site selections and approvals unchanged. Verify the rank log
shows the same physical home and site digest on each allocated node. For
backend checks first provision the approved image, devices, permissions and
libraries. Run one-node and two-node checks separately.

Record the four component commits, build and qualification run IDs,
conformance pins, site revision and hashes, ZIP hashes, pack inventory and
signer references against the exact candidate. Keep the system, partition,
architecture, build, rank count, job ID, outcomes and redacted logs in the
operator's evidence store. Keep cluster-specific records out of source
control. Track model-only and full-inventory discovery, failover, downloads,
restart, promotion, vLLM and cleanup as separate results. A control-plane
smoke test cannot establish GPU or distributed model behavior.
