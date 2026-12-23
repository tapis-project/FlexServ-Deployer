"""Assemble only published releases. Rebuild the inventory to check a promoted ZIP."""

import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from download_component_releases import COMPONENTS, download, resolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site_release"))
from verified import ARCH, check_elf, digest, read_json, require, verify_ui
from verified import inventory as pack_inventory

# This is the release verification key. Each site separately controls admission.
RELEASE_KEY = "OfC_Tc1E18qwS4lHDtWwccV8Ba2Fe2qP8Cg-H1TEU30"
TAPIS = {
    "tapisjob.manifest": Path("hpc_archive/tapisjob.manifest"),
    "app/run_flexserv.sh": Path("site_release/run_flexserv.sh"),
}


def published(component, version, directory):
    return download(resolve(component, "v" + version), directory)


def collect(work, version, commit, *, source=published, key=RELEASE_KEY):
    files = {}
    build = {
        "version": version,
        "commit": commit,
        "components": {},
        "targets": {
            platform: {"architecture": arch, "elf_machine": machine}
            for platform, (arch, machine) in ARCH.items()
        },
        "run": (os.environ.get("SOURCE_RUN_ID") or os.environ.get("GITHUB_RUN_ID"))
        if source is published
        else "local",
        "rehearsal": source is not published,
    }
    for component in COMPONENTS:
        directory = work / component
        identity, hashes = source(component, version, directory)
        meta = read_json((directory / "release.json").read_bytes())
        require(
            identity["tag"] == "v" + version
            and meta["repository"] == identity["repository"]
            and meta["version"] == version
            and meta["commit"] == identity["commit"]
            and re.fullmatch("[a-f0-9]{40}", meta["commit"])
            and (
                re.fullmatch("[1-9][0-9]*", str(meta["run"]))
                or (build["rehearsal"] and meta["run"] == "local")
            ),
            "Wrong source for " + component,
        )
        build["components"][component] = dict(
            **identity, assets=hashes, run=meta["run"]
        )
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
    packs = work / "pack"
    meta = read_json((packs / "pack-source.json").read_bytes())
    require(
        meta["version"] == version
        and meta["commit"] == build["components"]["pack"]["commit"]
        and set(meta["packs"]) == {p.name for p in packs.glob("*.zip")},
        "Wrong pack inventory",
    )
    build["packs"] = pack_inventory(packs, {"TACC": {"ed25519": key}}, version)
    for record in build["packs"].values():
        archive = record["archive"]
        require(
            meta["packs"][archive]
            == {k: record[k] for k in ("id", "version", "publisher")},
            f"Wrong pack identity for {archive}",
        )
        require(
            (packs / (archive + ".sha256")).read_text()
            == f"{record['zip_sha256']}  {archive}\n",
            f"Wrong pack checksum for {archive}",
        )
    for path in packs.glob("*.zip"):
        files["packs/" + path.name] = path
    for folder in ("app", "scripts"):
        for path in (Path("hpc_archive") / folder).rglob("*"):
            if path.is_file() and path.name != "install.sh":
                files[str(path.relative_to("hpc_archive"))] = path
    for file in ("install.py", "verified.py", "flexserv-launch", "start-installed.sh"):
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
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                executable = (
                    name.startswith("bin/")
                    or name.endswith(".sh")
                    or name in ("install.py", "flexserv-launch")
                )
                entry.external_attr = (0o100755 if executable else 0o100644) << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source_file, archive.open(entry, "w") as dest:
                    shutil.copyfileobj(source_file, dest)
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
        bundle(dest / "Tapis-FlexServ.zip", TAPIS, sys.argv[1] == "build")
