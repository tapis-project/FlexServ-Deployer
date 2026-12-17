"""Assemble only published releases. Rebuild the inventory to check a promoted ZIP."""

from pathlib import Path
import json
import os
import sys
import tempfile
import zipfile

from download_component_releases import COMPONENTS, download, resolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site_release"))
from install import ARCH, check_elf, digest, require, verify_packs, verify_ui


def collect(work, version, commit):
    files = {}
    build = dict(version=version, commit=commit, components={})
    for component in COMPONENTS:
        directory = work / component
        release = resolve(component, "v" + version)
        identity, hashes = download(release, directory)
        meta = json.loads((directory / "release.json").read_bytes())
        require(
            identity["tag"] == "v" + version
            and meta["repository"] == identity["repository"]
            and meta["version"] == version
            and meta["commit"] == identity["commit"],
            "Wrong source for " + component,
        )
        build["components"][component] = dict(**identity, assets=hashes)
    for arch, machine in ARCH.values():
        for component, filename in [
            ("gateway", "flexserv-gateway-linux-" + arch),
            ("fcs", "flexserv-fcs-linux-" + arch),
            ("fcs", "liball_smi_amd-" + arch + ".so"),
        ]:
            path = work / component / filename
            check_elf(path, machine)
            files["bin/" + filename] = path
    files["flexserv-ui.zip"] = work / "gateway/flexserv-ui.zip"
    with zipfile.ZipFile(files["flexserv-ui.zip"]) as z:
        build["ui_commit"] = verify_ui(z, version)
    policy = Path("hpc_archive/site/packs.yaml")
    files["examples/packs.yaml"] = policy
    packs = work / "pack"
    meta = json.loads((packs / "pack-source.json").read_bytes())
    require(
        meta["version"] == version
        and meta["commit"] == build["components"]["pack"]["commit"]
        and set(meta["packs"]) == {p.name for p in packs.glob("*.zip")},
        "Wrong pack inventory",
    )
    verify_packs(packs, policy, version)
    for path in packs.glob("*.zip"):
        files["packs/" + path.name] = path
    for folder in ("app", "scripts"):
        for path in (Path("hpc_archive") / folder).rglob("*"):
            if path.is_file():
                files[str(path.relative_to("hpc_archive"))] = path
    for file in ("install.py", "flexserv-launch", "start-installed.sh"):
        files[("scripts/" if file.endswith(".sh") else "") + file] = (
            Path("site_release") / file
        )
    files["BUILD.json"] = work / "BUILD.json"
    files["BUILD.json"].write_text(json.dumps(build, indent=2, sort_keys=True))
    files["integrity.json"] = work / "integrity.json"
    inventory = {
        n: digest(p.read_bytes()) for n, p in files.items() if n != "integrity.json"
    }
    files["integrity.json"].write_text(json.dumps(inventory, sort_keys=True))
    return files


def bundle(output, files, write):
    if write:
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
    with zipfile.ZipFile(output) as archive:
        require(
            sorted(archive.namelist()) == sorted(files), "Bundle inventory mismatch"
        )
        for name, path in files.items():
            require(
                archive.read(name) == path.read_bytes(), f"Changed bundle member {name}"
            )


if __name__ == "__main__":
    dest = Path("dist")
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = collect(
            Path(tmp), os.environ["RELEASE_VERSION"], os.environ["GITHUB_SHA"]
        )
        bundle(dest / "FlexServ-install.zip", files, sys.argv[1] == "build")
        bundle(
            dest / "Tapis-FlexServ.zip",
            {
                "tapisjob.manifest": Path("hpc_archive/tapisjob.manifest"),
                "app/run_flexserv.sh": Path("site_release/run_flexserv.sh"),
            },
            sys.argv[1] == "build",
        )
