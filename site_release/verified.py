"""Offline checks for both assembly and installation, independent of the scheduler."""

import base64
import hashlib
import io
import json
import re
import stat
from zipfile import ZipFile

import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ARCH = {"linux_x86_64": ("amd64", 62), "linux_aarch64": ("arm64", 183)}
OFFICIAL_IDS = {
    "io.flexserv.model",
    "io.flexserv.backend.sglang",
    "io.flexserv.backend.vllm",
    "io.tapis",
    "io.flexserv.ui.cluster",
    "io.flexserv.ui.inference",
    "io.flexserv.ui.tools",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate key {key!r}")
        result[key] = value
    return result


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep))


def read_yaml(data):
    doc = yaml.load(data, Loader=StrictLoader)
    require(isinstance(doc, dict), "Expected a YAML mapping")
    return doc


def read_json(data):
    return json.loads(data, object_pairs_hook=unique)


def within(request, limit):
    """Check the required permission subset, matching FCS Requires::fits_within."""
    for kind, needs in request.items():
        caps = limit.get(kind, {})
        if kind == "bashkit" and needs == "shell" and caps == "python":
            continue
        if kind not in ("files", "http", "exec"):
            if kind == "secrets":
                if not all(caps.get(alias) == ref for alias, ref in needs.items()):
                    return False
            elif kind not in ("host", "bashkit") or needs != caps:
                return False
            continue
        for alias, need in needs.items():
            field = "programs" if kind == "exec" else "access"
            need = need if isinstance(need, dict) else {field: need}
            if need.get("optional") is True:
                continue
            cap = caps.get(alias, {})
            cap = cap if isinstance(cap, dict) else {field: cap}
            if kind == "exec":
                if not set(need[field]).issubset(cap.get(field, [])):
                    return False
            elif not (
                need[field] == cap.get(field)
                or (need[field], cap.get(field)) == ("read", "write")
            ):
                return False
            if "credential" in need and need["credential"] != cap.get("credential"):
                return False
    return True


def checked_files(z):
    names = z.namelist()
    require(len(names) == len(set(names)), "Duplicate archive entry")
    for item in z.infolist():
        n = item.filename
        require(
            n
            and not n.startswith("/")
            and "\\" not in n
            and not set(n.rstrip("/").split("/")) & {"", ".", ".."}
            and stat.S_IFMT(item.external_attr >> 16)
            in (0, stat.S_IFREG, stat.S_IFDIR),
            f"Unsafe archive entry {n}",
        )
    return set(names)


def inventory(folder, publishers, version):
    """Return evidence about the signed bytes. This never confers site authorization."""
    result = {}
    compressed = 0
    expanded = 0
    for path in sorted(folder.glob("*.zip")):
        require(not path.is_symlink(), "Linked pack")
        size = path.stat().st_size
        compressed += size
        require(
            size <= 64 << 20 and compressed <= 256 << 20,
            "Pack archive size limit exceeded",
        )
        archive = path.read_bytes()
        with ZipFile(io.BytesIO(archive)) as z:
            entries = checked_files(z)
            expanded += sum(member.file_size for member in z.infolist())
            require(
                len(entries) <= 4096 and expanded <= 256 << 20,
                "Expanded pack limit exceeded",
            )
            [manifest] = [n for n in entries if n.endswith("/pack.yaml")]
            raw = z.read(manifest)
            doc = read_yaml(raw)
            require(
                doc.get("apiVersion") == "fcs.flexserv.tacc/v2"
                and doc.get("kind") == "Pack"
                and not set(doc)
                - {"apiVersion", "kind", "id", "version", "publisher", "files", "ui"},
                "Expected a v2 Pack manifest",
            )
            ident, publisher = doc["id"], doc["publisher"]
            require(ident not in result, f"Repeated pack {ident}")
            require(publisher in publishers, f"Untrusted publisher {publisher}")
            require(
                doc["version"] == version.split("-")[0], f"Wrong version for {ident}"
            )
            key = publishers[publisher]["ed25519"]
            require(re.fullmatch("[a-zA-Z0-9_-]{43}", key), "Invalid publisher key")
            prefix = (
                ("extension/fcs/" if doc.get("ui") else "")
                + ident.replace(".", "/")
                + "/"
            )
            require(manifest == prefix + "pack.yaml", f"Invalid namespace for {ident}")
            Ed25519PublicKey.from_public_bytes(
                base64.urlsafe_b64decode(key + "=")
            ).verify(z.read(prefix + "pack.sig"), raw)
            expected = {manifest, prefix + "pack.sig"}
            requests = {}
            for rel, sha in doc["files"].items():
                data = z.read(prefix + rel)
                require(digest(data) == sha, f"Modified {rel}")
                expected.add(prefix + rel)
                if rel.endswith(("/toolset.yaml", "/tool.yaml")) and not rel.startswith(
                    "templates/"
                ):
                    tool = read_yaml(data)
                    requires = tool.get("runtime", {}).get("requires", {})
                    if requires:
                        requests[rel] = requires
            rules = None
            if doc.get("ui"):
                expected.update(["extension.vsixmanifest", "[Content_Types].xml"])
                for rel, sha in doc["ui"].items():
                    require(
                        digest(z.read("extension/" + rel)) == sha, f"Modified UI {rel}"
                    )
                    expected.add("extension/" + rel)
                report = read_json(z.read("extension/scan.json"))
                rules = report.get("guidelines")
                require(
                    report["verdict"] == "pass"
                    and re.fullmatch("[a-f0-9]{64}", rules or "")
                    and report["ui"]
                    == {k: v for k, v in doc["ui"].items() if k != "scan.json"},
                    "Missing or stale UI review",
                )
            require(entries == expected, f"Unsigned or missing entries in {path.name}")
            result[ident] = {
                "id": ident,
                "version": doc["version"],
                "publisher": publisher,
                "publisher_pub": key,
                "sha256": digest(raw),
                "archive": path.name,
                "zip_sha256": digest(archive),
                "requests": requests,
                "scan_rules": rules,
                "files": doc["files"],
                "ui": doc.get("ui", {}),
            }
    require(result.keys() == OFFICIAL_IDS, "Official pack inventory mismatch")
    return result


def authorize(folder, trust, build):
    """Require both the release's exact archives and the site's immutable grants."""
    mode = trust.get("approval", "digest")
    require(mode in ("digest", "publisher"), "Invalid approval mode")
    publishers = trust["trusted_publishers"]
    packs = inventory(folder, publishers, build["version"])
    require(packs == build["packs"], "Official release inventory mismatch")
    pins = {}
    for item in trust.get("approved_packs", []):
        copies = pins.setdefault(item["id"], {})
        key = item["version"], item["publisher"], item["sha256"]
        require(key not in copies, f"Duplicate approval for {item['id']}")
        copies[key] = item["ceiling"]
    rules = trust.get("scan", {}).get("rules", [])
    for ident, pack in packs.items():
        if pack["scan_rules"] and rules:
            require(pack["scan_rules"] in rules, f"Unapproved scan rules for {ident}")
        key = pack["version"], pack["publisher"], pack["sha256"]
        if ident in pins or mode == "digest":
            require(key in pins.get(ident, {}), f"Exact approval required for {ident}")
            limit = pins[ident][key]
        else:
            publisher = publishers[pack["publisher"]]
            require(
                any(
                    ident == p
                    or p.endswith(".*")
                    and (ident == p[:-2] or ident.startswith(p[:-1]))
                    for p in publisher.get("namespaces", [])
                ),
                f"Namespace approval required for {ident}",
            )
            limit = publisher.get("ceiling", {})
        for rel, needs in pack["requests"].items():
            require(
                within(needs, limit), f"Permission approval required for {ident}/{rel}"
            )


def verify_ui(z, version):
    checked_files(z)
    revision = z.read("UI_COMMIT").decode().strip()
    require(re.fullmatch("[0-9a-f]{40}", revision), "Invalid UI revision")
    require(z.read("VERSION").decode().strip() == version, "Wrong UI version")
    page = z.read("index.html")
    require(
        b'"gateway":true' in page and f'data-version="{version}"'.encode() in page,
        "Expected connected Gateway UI",
    )
    for asset in (
        "gateway-host.js",
        "gateway-components.js",
        "gateway-frame.js",
        "gateway-layers.css",
    ):
        require(z.getinfo(asset).file_size, f"Empty UI asset {asset}")
    require(
        any(
            re.fullmatch(r"nsh[.].+[.]wasm", n) and z.getinfo(n).file_size
            for n in z.namelist()
        ),
        "Missing Native Shell runtime",
    )
    return revision


def check_elf(path, machine):
    with path.open("rb") as stream:
        header = stream.read(20)
    require(
        header[:6] == b"\x7fELF\x02\x01"
        and int.from_bytes(header[18:20], "little") == machine,
        f"Invalid Linux binary {path}",
    )
