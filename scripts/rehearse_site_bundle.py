"""Exercise assembly on local component assets only. The result cannot be promoted."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from download_component_releases import COMPONENTS, download
from site_bundle import RELEASE_KEY, TAPIS, bundle, collect, digest, read_json, require


def rehearse(inputs, version, output, key, commit):
    def local(component, release_version, directory):
        folder = inputs / component
        meta = read_json((folder / "release.json").read_bytes())
        repository, branch = COMPONENTS[component]
        assets = []
        for path in sorted(folder.iterdir()):
            require(
                path.is_file() and not path.is_symlink(), f"Unexpected entry {path}"
            )
            assets.append(
                {
                    "name": path.name,
                    "size": path.stat().st_size,
                    "digest": "sha256:" + digest(path.read_bytes()),
                }
            )
        return download(
            {
                "repository": repository,
                "branch": branch,
                "tag": "v" + release_version,
                "commit": meta["commit"],
                "release": {"assets": assets},
            },
            directory,
            fetch=lambda _, asset, destination: shutil.copyfile(
                folder / asset["name"], destination
            ),
        )

    require(
        not output.exists() or not any(output.iterdir()),
        "Use an empty rehearsal directory",
    )
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = collect(Path(tmp), version, commit, source=local, key=key)
        archives = {"FlexServ-install.zip": files, "Tapis-FlexServ.zip": TAPIS}
        for name, contents in archives.items():
            bundle(output / name, contents, True)
            bundle(output / name, contents, False)
        record = read_json(files["BUILD.json"].read_bytes())
        record["archives"] = {
            name: digest((output / name).read_bytes()) for name in archives
        }
        (output / "rehearsal.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--publisher-key", default=RELEASE_KEY)
    args = parser.parse_args()
    rehearse(
        args.inputs,
        args.version,
        args.output,
        args.publisher_key,
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
