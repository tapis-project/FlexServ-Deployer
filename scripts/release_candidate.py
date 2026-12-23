"""Seal one Actions candidate or verify its exact files before publication."""

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

env = os.environ
root = Path("dist")
version = env["RELEASE_VERSION"]
source = env.get("SOURCE_RUN_ID", "")
tag = "v" + version
repo = env["GITHUB_REPOSITORY"]
run = source or env["GITHUB_RUN_ID"]
identity = {
    "repository": repo,
    "commit": env["GITHUB_SHA"],
    "version": version,
    "run": run,
    "build_only": bool(source) or env["PUBLISH"] != "true",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"]))


def validate():
    require(
        re.fullmatch(
            r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:-(?:alpha|beta|rc)\d+)?",
            version,
            re.ASCII,
        ),
        "Use a numeric version like 2.0.0 or 2.0.0-alpha2",
    )
    if env.get("SKIP") == "true" and "-" not in version:
        require(env.get("REASON", "").strip(), "Stable overrides require skip_reason")
    if source:
        require(
            env["PUBLISH"] == "true" and re.fullmatch("[1-9][0-9]*", source),
            "source_run_id requires publishing and a numeric run ID",
        )
        prior = api("actions/runs/" + source)
        require(
            prior["repository"]["full_name"] == repo
            and prior["head_repository"]["full_name"] == repo
            and prior["event"] == "workflow_dispatch"
            and prior["conclusion"] == "success"
            and prior["run_attempt"] == 1
            and prior["head_sha"] == identity["commit"]
            and prior["path"]
            == env["GITHUB_WORKFLOW_REF"].split("@")[0].removeprefix(repo + "/"),
            "Select a successful manual run of this workflow at this commit",
        )
        artifacts = api(f"actions/runs/{source}/artifacts?name=candidate")["artifacts"]
        require(
            len(artifacts) == 1 and artifacts[0]["expired"] is False,
            "Missing or expired candidate",
        )
    if env["PUBLISH"] == "true":
        refs = api("git/matching-refs/tags/" + tag)
        if any(r["ref"] == "refs/tags/" + tag for r in refs):
            require(
                source and api("commits/" + tag)["sha"] == identity["commit"],
                "Published tags cannot be reused for changed builds",
            )
            # A retry after a partially uploaded release can add only missing assets.
            return api("releases/tags/" + tag)
    return None


def verify_uploaded(release, *, complete):
    expected = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()
    }
    remaining = set(expected)
    for asset in release["assets"]:
        name = asset["name"]
        require(
            name in remaining and asset.get("digest") == "sha256:" + expected[name],
            f"Published asset differs from the candidate: {name}",
        )
        remaining.remove(name)
    require(not complete or not remaining, "Incomplete publication")
    return sorted(str(root / name) for name in remaining)


def seal(write):
    meta = root / "release.json"
    sums = root / "release-assets.sha256"
    with zipfile.ZipFile(root / "FlexServ-install.zip") as archive:
        build = json.loads(archive.read("BUILD.json"))
    require(
        build.get("rehearsal") is False
        and build.get("version") == identity["version"]
        and build.get("commit") == identity["commit"]
        and build.get("run") == run,
        "Wrong release build or local rehearsal",
    )
    with zipfile.ZipFile(root / "Tapis-FlexServ.zip") as archive:
        require(
            archive.getinfo("app/run_flexserv.sh").external_attr >> 16 & 0o111,
            "Launcher must be executable",
        )
    archives = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("FlexServ-install.zip", "Tapis-FlexServ.zip")
    }
    record = dict(**identity, build=build, archives=archives)
    if write:
        meta.write_text(json.dumps(record, sort_keys=True) + "\n")
    require(
        json.loads(meta.read_text()) == record,
        "Wrong release candidate or hash mismatch",
    )
    files = sorted(p for p in root.iterdir() if p != sums)
    require(
        all(
            p.is_file() and not p.is_symlink() and re.fullmatch(r"[\w.-]+", p.name)
            for p in files
        ),
        "Invalid release entry",
    )
    names = {p.name for p in files} - {meta.name}
    expected = {"FlexServ-install.zip", "Tapis-FlexServ.zip"}
    require(names == expected, f"Incorrect asset list: {names ^ expected}")
    lines = []
    for path in files:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                require(
                    archive.namelist() and archive.testzip() is None, "Corrupt archive"
                )
        with path.open("rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1048576), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
        lines.append(f"{digest}  {path.name}\n")
    if write:
        sums.write_text("".join(lines))
    require(sums.read_text() == "".join(lines), "Release asset hash mismatch")


def publish():
    require(env["PUBLISH"] == "true", "Publication must be requested")
    if "-" not in version and env.get("SKIP") != "true":
        require(
            env.get("INTEGRATION_RESULT") == "success",
            "Stable publication requires successful integration",
        )
    prior = validate()
    seal(False)
    if prior:
        remaining = verify_uploaded(prior, complete=False)
        if remaining:
            subprocess.run(["gh", "release", "upload", tag, *remaining], check=True)
        verify_uploaded(api("releases/tags/" + tag), complete=True)
        return
    notes = f"Source {identity['commit']} · Actions run {run}"
    if env.get("SKIP") == "true":
        notes += f"\nIntegration tests skipped by {env['GITHUB_ACTOR']}. Reason: {env['REASON'].strip()}"
    else:
        notes += "\nIntegration tests " + (
            "optional for prerelease" if "-" in version else "passed"
        )
    args = [
        "gh",
        "release",
        "create",
        tag,
        "--target",
        identity["commit"],
        "--title",
        tag,
        "--notes",
        notes,
    ]
    if "-" in version:
        args.append("--prerelease")
    subprocess.run(args + sorted(map(str, root.iterdir())), check=True)
    verify_uploaded(api("releases/tags/" + tag), complete=True)


if __name__ == "__main__":
    {
        "validate": validate,
        "seal": lambda: seal(True),
        "verify": lambda: seal(False),
        "publish": publish,
    }[sys.argv[1]]()
