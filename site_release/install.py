#!/usr/bin/env python3
"""Offline site installer. Only read static metadata, even on a cross-architecture login node."""

import argparse
import fcntl
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from zipfile import ZipFile

from verified import (
    ARCH,
    authorize,
    check_elf,
    digest,
    read_json,
    read_yaml,
    require,
    verify_ui,
)

HERE = Path(__file__).resolve().parent
VERSION = r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}(?:-(?:alpha|beta|rc)[0-9]+)?"


def name(value):
    require(
        re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value),
        f"Invalid identifier {value!r}",
    )
    return value


def materialize(home, platform, version):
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
    with ZipFile(HERE / "flexserv-ui.zip") as z:
        revision = verify_ui(z, version)
        require(
            revision == json.loads((HERE / "BUILD.json").read_bytes())["ui_commit"],
            "Unexpected UI revision",
        )
        z.extractall(home / "ui")
    (home / "pack-tag.txt").write_text("v" + version + "\n")
    shutil.copyfile(HERE / "BUILD.json", home / "BUILD.json")
    manifest = {
        "software_id": "flexserv",
        "version": version,
        "installation_type": "native",
        "platform": {"sys_arch": platform},
        "executables": {"gateway": "bin/flexserv-gateway", "fcs": "bin/fcs"},
        "build_id": home.name,
    }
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


def metadata(path):
    return read_json(path.read_bytes())


def check_files(root, files):
    for rel, sha in files.items():
        path = root / rel
        require(
            path.resolve() == path and root in path.parents and ".." not in path.parts,
            f"Invalid file path {rel}",
        )
        require(digest(path.read_bytes()) == sha, f"Corrupt file {rel}")


def validate_home(home, parent, platform, trust):
    require(
        home.parent == parent and home.resolve(strict=True) == home,
        f"Build outside {parent}",
    )
    manifest = metadata(home / "installation.yaml")
    build = metadata(home / "BUILD.json")
    require(
        manifest["version"] == build["version"] == parent.name
        and manifest["platform"]["sys_arch"] == platform
        and manifest["build_id"] == home.name
        and build["targets"].get(platform)
        == {"architecture": ARCH[platform][0], "elf_machine": ARCH[platform][1]},
        f"Incompatible build {home}",
    )
    files = metadata(home / "integrity.json")
    entries = list(home.rglob("*"))
    require(
        not any(p.is_symlink() for p in entries)
        and {str(p.relative_to(home)) for p in entries if p.is_file()}
        == set(files) | {"integrity.json"},
        "Installed file inventory mismatch",
    )
    check_files(home, files)
    for target in ("flexserv-gateway", "fcs", "liball_smi_amd.so"):
        path = home / "bin" / target
        require(os.access(path, os.R_OK | os.X_OK), f"Inaccessible binary {target}")
        check_elf(path, ARCH[platform][1])
    authorize(home / "packs", trust, build)
    return build["packs"]["io.flexserv.backend"]


def stage_program_specs(system, home, catalog, backend):
    """Keep each verified parser snapshot beside its own link to the live site."""
    site = system / "sites" / name(home.name)
    site.mkdir(parents=True, exist_ok=True)
    switch(site / "site.yaml", catalog)
    specs = site / "program-specs"
    specs.mkdir(exist_ok=True)
    with ZipFile(home / "packs" / backend["archive"]) as archive:
        for engine in ("vllm", "sglang"):
            prefix = engine + "/conf/versions/"
            versions = [
                path for path in backend["files"]
                if path.startswith(prefix) and path.endswith(".json")
            ]
            require(len(versions) == 1, f"Expected one signed {engine} version.")
            path = versions[0]
            data = archive.read("io/flexserv/backend/" + path)
            require(digest(data) == backend["files"][path], f"Modified {path}.")
            arguments = read_json(data)["arguments"]
            require(
                arguments["version"] == Path(path).stem and arguments["options"],
                f"Invalid signed {engine} argument specification.",
            )
            encoded = json.dumps(arguments, separators=(",", ":")).encode()
            require(len(encoded) <= 1024 * 1024, f"{engine} arguments exceed 1 MiB.")
            target = specs / (engine + ".json")
            require(not target.is_symlink(), f"Unexpected link at {target}.")
            target.write_bytes(encoded)
            target.chmod(0o644)


def site_inputs(args):
    catalog = args.site_config.resolve(strict=True)
    inputs = {"catalog": catalog}
    data = read_yaml(catalog.read_bytes())
    require(
        set(data) == {"schema_version", "site"}
        and data["schema_version"] == 6
        and data["site"]["id"] == name(args.site),
        "A matching v6 site is required",
    )
    site = data["site"]
    if args.site_overrides:
        inputs["overrides"] = args.site_overrides.resolve(strict=True)
        overrides = read_yaml(inputs["overrides"].read_bytes())
        require(
            set(overrides) == {"schema_version", "site_id", "packs"}
            and overrides["schema_version"] == 6
            and overrides["site_id"] == args.site
            and isinstance(overrides["packs"], dict)
            and all(
                isinstance(patch, dict)
                and all(
                    isinstance(patch.get(section, {}), dict)
                    for section in ("variables", "resources", "connections", "policies")
                )
                for patch in overrides["packs"].values()
            ),
            "Invalid v6 overrides or site ID",
        )
    system = site["systems"].get(name(args.system))
    require(system, f"Unknown system {args.system}")
    targets = {}
    roots = set()
    for part in args.partitions.split(","):
        profile = system["partitions"].get(name(part))
        require(
            profile
            and profile.get("sys_arch") in ARCH
            and part not in targets
            and part not in ("catalog", "overrides"),
            f"{part}: invalid partition, duplicate or unsupported architecture",
        )
        variables = {
            **site.get("variables", {}),
            **system.get("variables", {}),
            **profile.get("variables", {}),
        }
        shared = Path(variables["flexserv_shared_resource_dir"])
        private = variables["flexserv_user_resource_dir"]
        require(
            isinstance(private, str)
            and re.fullmatch(
                r"(?:HOST_EVAL\(\$[A-Za-z_][A-Za-z_0-9]*\)(?:/[^$]*)?|/[^$]+)", private
            )
            and not {"..", "."}.intersection(private.split("/"))
            and private.rstrip("/") != str(shared),
            f"{part}: invalid or shared private root",
        )
        require(
            shared.is_absolute()
            and shared != Path("/")
            and not {"..", "."}.intersection(
                variables["flexserv_shared_resource_dir"].split("/")
            )
            and shared.is_dir()
            and not re.search(r"[;\r\n$]", str(shared))
            and os.access(shared, os.W_OK | os.X_OK),
            f"{part}: expected a writable absolute shared root",
        )
        roots.add(shared.resolve())
        targets[part] = profile["sys_arch"]
    require(len(roots) == 1, "Partitions must use the same shared root")
    return roots.pop() / "software/flexserv", inputs, site["pack_trust"], targets


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_tree(root):
    for p in sorted(root.rglob("*"), reverse=True):
        if not p.is_symlink():
            sync(p)
    sync(root)
    sync(root.parent)


def switch(path, target):
    tmp = path.with_name(".next-" + uuid.uuid4().hex)
    tmp.symlink_to(target)
    tmp.replace(path)
    sync(path.parent)


def transaction(base, previous, new, created):
    """Record the old selection before staging, including an absent first install."""
    tmp = base / ".journal.tmp"
    tmp.write_text(
        json.dumps(
            {
                "previous": previous.name if previous else None,
                "new": new.name,
                "created": [str(h.relative_to(base)) for h in created],
            }
        )
    )
    sync(tmp)
    tmp.replace(base / ".journal")
    sync(base)


def recover(base):
    journal = base / ".journal"
    data = metadata(journal)
    active = base / ".active"
    if data["previous"] is None:
        active.unlink(missing_ok=True)
        for item in ("systems", "bin"):
            link = base / item
            if link.is_symlink() and link.readlink() == Path(".active") / item:
                link.unlink()
        require(
            not any(os.path.lexists(base / item) for item in ("systems", "bin")),
            "Unable to restore absence",
        )
    else:
        previous = base / ".snapshots" / name(data["previous"])
        require(
            previous.is_dir() and not previous.is_symlink(), "Missing previous snapshot"
        )
        switch(active, previous)
        for item in ("systems", "bin"):
            require(
                (base / item).resolve(strict=True) == previous / item, "Recovery failed"
            )
        for path in (previous / "systems").rglob("*"):
            if path.is_symlink():
                path.resolve(strict=True)
    sync(base)
    for rel in data["created"]:
        parts = Path(rel).parts
        require(
            len(parts) == 3
            and parts[0] == "installations"
            and re.fullmatch(VERSION, parts[1])
            and re.fullmatch("[a-f0-9]{32}", parts[2]),
            "Invalid journal build",
        )
        if (base / rel).exists():
            shutil.rmtree(base / rel)
    snapshot = base / ".snapshots" / name(data["new"])
    if snapshot.exists():
        shutil.rmtree(snapshot)
    journal.unlink()
    sync(base)


def verify_selection(base, snapshot, expected):
    require(
        (base / "bin/flexserv-launch").resolve(strict=True)
        == snapshot / "bin/flexserv-launch",
        "Launcher switch failed",
    )
    for path, target in expected.items():
        require(
            (base / path.relative_to(snapshot)).resolve(strict=True) == target,
            f"Selection check failed at {path}",
        )


def install(args):
    base, inputs, trust, targets = site_inputs(args)
    require(not args.build_id or args.activate, "--build-id requires --activate")
    require(
        not args.make_default or args.activate, "--make-default requires --activate"
    )
    base.mkdir(parents=True, exist_ok=True)
    require(base.resolve() == base, "Installation root cannot be a symlink")
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (base / ".journal").exists():
            recover(base)
            raise ValueError(
                "Recovered the interrupted operation. Review and rerun the command."
            )
        digests = {p: digest(p.read_bytes()) for p in inputs.values()}
        require(
            site_inputs(args) == (base, inputs, trust, targets),
            "Site configuration changed",
        )
        active = base / ".active"
        snapshots = base / ".snapshots"
        snapshots.mkdir(exist_ok=True)
        previous = active.resolve(strict=True) if active.is_symlink() else None
        require(
            not snapshots.is_symlink()
            and (
                not os.path.lexists(active) or previous and previous.parent == snapshots
            ),
            "Invalid selection root",
        )
        for item in ("systems", "bin"):
            link = base / item
            require(
                (
                    previous
                    and link.is_symlink()
                    and link.readlink() == Path(".active") / item
                )
                or (not previous and not os.path.lexists(link)),
                f"Unexpected selection tree {link}",
            )
        version = args.activate or metadata(HERE / "BUILD.json")["version"]
        require(re.fullmatch(VERSION, version), "Invalid version")
        parent = base / "installations" / version
        require(parent.resolve() == parent, "Linked installations tree")
        builds = {}
        if not args.activate:
            files = metadata(HERE / "integrity.json")
            required = {"BUILD.json", "flexserv-launch", "flexserv-ui.zip"}
            required.update(
                str(p.relative_to(HERE))
                for d in ("app", "bin", "scripts", "packs")
                for p in (HERE / d).rglob("*")
                if p.is_file()
            )
            require(required <= files.keys(), "Incomplete installer inventory")
            check_files(HERE, files)
            builds = {
                platform: parent / uuid.uuid4().hex
                for platform in set(targets.values())
            }
            with ZipFile(HERE / "flexserv-ui.zip") as z:
                unpacked = sum(i.file_size for i in z.infolist())
            size = unpacked + sum((HERE / file).stat().st_size for file in files)
            require(
                shutil.disk_usage(base).free >= size * len(builds),
                "Insufficient free space",
            )
        else:
            require(previous is not None, "No installed builds")
        new = snapshots / uuid.uuid4().hex
        transaction(base, previous, new, builds.values())
        try:
            if previous:
                shutil.copytree(previous, new, symlinks=True)
            else:
                (new / "bin").mkdir(parents=True)
                (new / "systems").mkdir()
            system = new / "systems" / args.system
            system.mkdir(exist_ok=True)
            expected = {}
            for key in ("catalog", "overrides"):
                link = system / key
                if key in inputs:
                    require(
                        not link.is_symlink() or link.resolve() == inputs[key],
                        f"Keep persistent {key} at {link.resolve()}",
                    )
                    switch(link, inputs[key])
                    expected[link] = inputs[key]
                else:
                    require(
                        not os.path.lexists(link),
                        "Existing site overrides must be supplied",
                    )
            if not args.activate:
                launcher = new / "bin/flexserv-launch"
                shutil.copyfile(HERE / "flexserv-launch", launcher)
                launcher.chmod(0o755)
            for part, platform in targets.items():
                folder = system / part
                selected = folder / "versions" / version
                current = folder / "current"
                selected.parent.mkdir(parents=True, exist_ok=True)
                for link in (selected, current):
                    require(
                        not os.path.lexists(link)
                        or (link.is_symlink() and link.is_dir()),
                        f"{part}: invalid selection {link}",
                    )
                try:
                    if args.activate:
                        home = (
                            parent / name(args.build_id) if args.build_id else selected
                        ).resolve(strict=True)
                    else:
                        home = builds[platform]
                        if not home.exists():
                            materialize(home, platform, version)
                            sync_tree(home)
                    backend = validate_home(home, parent, platform, trust)
                    stage_program_specs(system, home, inputs["catalog"], backend)
                except Exception as error:
                    raise ValueError(
                        f"{part}: {type(error).__name__}: {error}"
                    ) from error
                original = selected.resolve() if selected.is_symlink() else None
                default = current.resolve() if current.is_symlink() else None
                if args.activate or not original:
                    switch(selected, home)
                    original_target = home
                else:
                    original_target = original
                if not default or (
                    args.activate
                    and (not args.build_id or args.make_default or default == original)
                ):
                    switch(current, home)
                    default = home
                expected[selected] = original_target
                expected[current] = default
                print(f"{part}: {home}")
            require(
                all(digest(p.read_bytes()) == sha for p, sha in digests.items()),
                "Site configuration changed",
            )
            sync_tree(new)
            if not previous:
                for item in ("systems", "bin"):
                    (base / item).symlink_to(Path(".active") / item)
            switch(active, new)
            verify_selection(base, new, expected)
        except BaseException:
            recover(base)
            raise
        (base / ".journal").unlink()
        sync(base)
    print(
        "Offline checks passed. Compute-node libraries and drivers are checked at runtime."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-config", type=Path, required=True)
    parser.add_argument("--site-overrides", type=Path)
    for option in ("site", "system", "partitions"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--activate", metavar="VERSION")
    parser.add_argument("--build-id")
    parser.add_argument("--make-default", action="store_true")
    os.umask(0o022)
    try:
        install(parser.parse_args())
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
