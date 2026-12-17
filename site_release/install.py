#!/usr/bin/env python3
"""Offline site installer. Only read static metadata, even on a cross-architecture login node."""

import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
from zipfile import ZipFile

import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

HERE = Path(__file__).resolve().parent
ARCH = {"linux_x86_64": ("amd64", 62), "linux_aarch64": ("arm64", 183)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def name(value):
    require(
        re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value),
        f"Invalid identifier {value!r}",
    )
    return value


def within(request, limit):
    """Fail closed on unfamiliar or expanded tool permissions."""
    if isinstance(request, dict):
        if "access" in request:
            request = {k: v for k, v in request.items() if k != "optional"}
            if isinstance(limit, str):
                limit = {"access": limit}
        return isinstance(limit, dict) and all(
            k in limit and within(v, limit[k]) for k, v in request.items()
        )
    if isinstance(request, list):
        return isinstance(limit, list) and all(x in limit for x in request)
    return request == limit or (request == "read" and limit == "write")


def checked_files(z):
    names = z.namelist()
    require(len(names) == len(set(names)), "Duplicate archive entry")
    for n in names:
        require(
            n and not n.startswith("/") and "\\" not in n and ".." not in n.split("/"),
            "Unsafe archive entry",
        )
    return set(names)


def verify_packs(folder, policy, version, ui=None):
    approvals = yaml.safe_load(policy.read_bytes())
    pins = {p["id"]: p for p in approvals["packs"]}
    require(len(pins) == len(approvals["packs"]), "Duplicate pack approval")
    seen = set()
    for path in sorted(folder.glob("*.zip")):
        with ZipFile(path) as z:
            entries = checked_files(z)
            [inventory] = [n for n in entries if n.endswith("/pack.yaml")]
            raw = z.read(inventory)
            doc = yaml.safe_load(raw)
            ident = doc["id"]
            require(
                ident in pins and ident not in seen,
                f"Unapproved or repeated pack {ident}",
            )
            seen.add(ident)
            pin = pins[ident]
            require(
                doc["publisher"] == pin["publisher"]
                and doc["version"] == version.split("-")[0],
                f"Unexpected publisher or version for {ident}",
            )
            key = approvals["trusted_publishers"][pin["publisher"]]["ed25519"]
            prefix = inventory[: -len("pack.yaml")]
            Ed25519PublicKey.from_public_bytes(
                base64.urlsafe_b64decode(key + "=")
            ).verify(z.read(prefix + "pack.sig"), raw)
            pin.update(version=doc["version"], sha256=digest(raw))
            expected = {inventory, prefix + "pack.sig"}
            for rel, sha in doc["files"].items():
                data = z.read(prefix + rel)
                require(digest(data) == sha, f"Modified {rel}")
                expected.add(prefix + rel)
                if rel.endswith("/tool.yaml"):
                    tool = yaml.safe_load(data)
                    require(
                        within(
                            tool.get("runtime", {}).get("requires", {}), pin["ceiling"]
                        ),
                        f"Permission approval required for {ident}/{rel}",
                    )
            if doc.get("ui"):
                expected.update(["extension.vsixmanifest", "[Content_Types].xml"])
                for rel, sha in doc["ui"].items():
                    require(
                        digest(z.read("extension/" + rel)) == sha, f"Modified UI {rel}"
                    )
                    expected.add("extension/" + rel)
                report = json.loads(z.read("extension/scan.json"))
                require(
                    report["verdict"] == "pass"
                    and report["ui"]
                    == {k: v for k, v in doc["ui"].items() if k != "scan.json"},
                    "Missing or stale UI review",
                )
                if ui:
                    package = json.loads(z.read("extension/package.json"))
                    dest = (
                        ui
                        / "extensions"
                        / name(package["publisher"] + "." + package["name"])
                    )
                    dest.mkdir()
                    for rel in doc["ui"]:
                        require(
                            not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                            "Unsafe UI path",
                        )
                        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                        (dest / rel).write_bytes(z.read("extension/" + rel))
            require(entries == expected, f"Unsigned or missing entries in {path.name}")
    require(seen and seen == set(pins), "Official pack inventory mismatch")
    return approvals


def check_elf(path, machine):
    with path.open("rb") as stream:
        header = stream.read(20)
    require(
        header[:6] == b"\x7fELF\x02\x01"
        and int.from_bytes(header[18:20], "little") == machine,
        f"Invalid Linux binary {path}",
    )


def materialize(home, platform, version, policy):
    arch, machine = ARCH[platform]
    (home / "bin").mkdir(parents=True)
    for src, dst in [
        (f"flexserv-gateway-linux-{arch}", "flexserv-gateway"),
        (f"flexserv-fcs-linux-{arch}", "fcs"),
        (f"liball_smi_amd-{arch}.so", "liball_smi_amd.so"),
    ]:
        check_elf(HERE / "bin" / src, machine)
        shutil.copyfile(HERE / "bin" / src, home / "bin" / dst)
        (home / "bin" / dst).chmod(0o755)
    for folder in ["scripts", "app", "packs"]:
        shutil.copytree(HERE / folder, home / folder)
        # The administrator may have extracted the ZIP with a private umask.
        (home / folder).chmod(0o755)
        for path in (home / folder).rglob("*"):
            path.chmod(0o755 if path.is_dir() or path.suffix == ".sh" else 0o644)
    ui = home / "workbench"
    with ZipFile(HERE / "flexserv-ui.zip") as z:
        checked_files(z)
        require(z.read("VERSION").decode().strip() == version, "Wrong UI version")
        z.extractall(ui)
    require((ui / "index.html").is_file(), "Incomplete UI")
    approvals = verify_packs(home / "packs", policy, version, ui)
    extensions = ui / "extensions"
    (extensions / "index.json").write_text(
        json.dumps(
            {
                "extensions": sorted(
                    p.name
                    for p in extensions.iterdir()
                    if (p / "package.json").is_file()
                )
            }
        )
    )
    (home / "site").mkdir()
    (home / "site/packs.yaml").write_text(yaml.safe_dump(approvals))
    (home / "pack-tag.txt").write_text("v" + version + "\n")
    shutil.copyfile(HERE / "BUILD.json", home / "BUILD.json")
    manifest = dict(
        software_id="flexserv",
        version=version,
        installation_type="native",
        platform=dict(sys_arch=platform),
        executables={"gateway": "bin/flexserv-gateway", "fcs": "bin/fcs"},
        build_id=home.name,
    )
    (home / "installation.yaml").write_text(json.dumps(manifest, indent=2))
    (home / "integrity.json").write_text(
        json.dumps(
            {
                str(p.relative_to(home)): digest(p.read_bytes())
                for p in home.rglob("*")
                if p.is_file()
            }
        )
    )


def switch(path, target):
    tmp = path.with_name(".next-" + uuid.uuid4().hex)
    tmp.symlink_to(target)
    tmp.replace(path)


def install(args):
    catalog = args.site_config.resolve(strict=True)
    data = yaml.safe_load(catalog.read_bytes())
    require(data["schema_version"] == 5, "A v5 partition catalog is required")
    [site] = [s for s in data["sites"] if s["site"] == name(args.site)]
    system = site["systems"][name(args.system)]
    shared = Path(system["flexserv_shared_resource_dir"])
    require(
        shared.is_absolute() and shared.is_dir() and os.access(shared, os.W_OK),
        "Expected a writable absolute shared root",
    )
    require(
        ";" not in str(shared), "Shared path cannot contain the pack list delimiter"
    )
    base = shared.resolve() / "software/flexserv"
    targets = {}
    for part in args.partitions.split(","):
        profile = system["partitions"].get(name(part))
        require(
            profile and profile.get("sys_arch") in ARCH and part not in targets,
            f"{part}: invalid partition, duplicate or unsupported architecture",
        )
        targets[part] = profile["sys_arch"]
    config = args.fcs_site.resolve(strict=True)
    for filename in ["site_config.yaml", "connections.yaml", "packs.yaml"]:
        require(
            isinstance(yaml.safe_load((config / filename).read_bytes()), dict),
            f"Invalid {filename}",
        )
    policy = config / "packs.yaml"
    version = name(
        args.activate or json.loads((HERE / "BUILD.json").read_text())["version"]
    )
    require(not args.build_id or args.activate, "--build-id requires --activate")
    require(
        not args.make_default or args.activate, "--make-default requires --activate"
    )
    if not args.activate:
        for rel, sha in json.loads((HERE / "integrity.json").read_text()).items():
            require(
                digest((HERE / rel).read_bytes()) == sha,
                f"Corrupt installer file {rel}",
            )
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selections = base / "systems" / args.system
        bindings = {"catalog": catalog, "site": config}
        for key, path in bindings.items():
            link = selections / key
            require(
                not os.path.lexists(link) or link.resolve() == path,
                f"Keep persistent {key} at {link.resolve()}",
            )
        changes = {}
        created = []
        builds = {}
        previous = {}
        try:
            for part, platform in targets.items():
                folder = selections / part
                selected = folder / "versions" / version
                current = folder / "current"
                parent = base / "installations" / version
                if args.activate:
                    home = (
                        parent / name(args.build_id) if args.build_id else selected
                    ).resolve(strict=True)
                    require(
                        home.parent == parent, f"{part}: build outside version tree"
                    )
                    meta = json.loads((home / "installation.yaml").read_text())
                    require(
                        meta["version"] == version
                        and meta["platform"]["sys_arch"] == platform
                        and meta["build_id"] == home.name,
                        f"{part}: incompatible build",
                    )
                    for rel, sha in json.loads(
                        (home / "integrity.json").read_text()
                    ).items():
                        require(
                            digest((home / rel).read_bytes()) == sha,
                            f"{part}: damaged {rel}",
                        )
                    require(
                        verify_packs(home / "packs", policy, version)
                        == yaml.safe_load((home / "site/packs.yaml").read_bytes()),
                        "Approval policy changed",
                    )
                else:
                    if platform not in builds:
                        home = parent / uuid.uuid4().hex
                        created.append(home)
                        try:
                            materialize(home, platform, version, policy)
                        except Exception as error:
                            raise ValueError(
                                f"{part}: {type(error).__name__}: {error}"
                            ) from error
                        builds[platform] = home
                    home = builds[platform]
                for link in (selected, current):
                    require(
                        not os.path.lexists(link)
                        or (link.is_symlink() and link.is_dir()),
                        f"{part}: invalid selection {link}",
                    )
                if args.activate or not selected.is_symlink():
                    changes[selected] = home
                if not current.is_symlink() or (
                    args.activate
                    and (
                        not args.build_id
                        or args.make_default
                        or current.resolve().parent == parent
                    )
                ):
                    changes[current] = home
                print(f"{part}: {home}")
            # Only after all checks have passed may selections become visible.
            for key, path in bindings.items():
                if not (selections / key).is_symlink():
                    changes[selections / key] = path
            launcher = base / "bin/flexserv-launch"
            if not args.activate:
                launcher.parent.mkdir(exist_ok=True)
                tmp = launcher.with_suffix(".new")
                shutil.copyfile(HERE / "flexserv-launch", tmp)
                tmp.chmod(0o755)
                tmp.replace(launcher)
            for link, home in changes.items():
                link.parent.mkdir(parents=True, exist_ok=True)
                previous[link] = link.readlink() if link.is_symlink() else None
                switch(link, home)
        except BaseException:
            for link, old in reversed(list(previous.items())):
                if old is None:
                    link.unlink(missing_ok=True)
                else:
                    switch(link, old)
            for home in created:
                if home.exists():
                    shutil.rmtree(home)
            raise
    print(
        "Offline checks passed. Compute-node libraries and drivers are checked at runtime."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("site-config", "site", "system", "partitions", "fcs-site"):
        parser.add_argument(
            "--" + option,
            required=True,
            type=Path if option in ("site-config", "fcs-site") else str,
        )
    parser.add_argument("--activate", metavar="VERSION")
    parser.add_argument("--build-id")
    parser.add_argument("--make-default", action="store_true")
    os.umask(0o022)
    install(parser.parse_args())
