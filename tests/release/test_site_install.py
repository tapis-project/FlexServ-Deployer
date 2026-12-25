"""Offline multi-partition checks, with no scheduler or Linux executable required."""

import argparse
import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "site_release"))
import install
import verified


class Site(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        self.base = root / "software/flexserv"
        self.system = self.base / "systems/cluster"
        for folder in ["scripts", "app", "bin", "packs", "policy"]:
            (root / folder).mkdir()
        (root / "flexserv-launch").write_text("test")
        (root / "integrity.json").write_text("{}")
        for arch, machine in install.ARCH.values():
            for file in [
                "flexserv-gateway-linux-" + arch,
                "flexserv-fcs-linux-" + arch,
                "liball_smi_amd-" + arch + ".so",
            ]:
                (root / "bin" / file).write_bytes(
                    b"\x7fELF\x02\x01" + bytes(12) + machine.to_bytes(2, "little")
                )
        self.key = Ed25519PrivateKey.generate()
        pub = (
            base64.urlsafe_b64encode(
                self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            )
            .decode()
            .rstrip("=")
        )
        self.publishers = {
            "TACC": {
                "ed25519": pub,
                "namespaces": ["io.flexserv.*", "io.tapis"],
                "ceiling": {"host": "read"},
            }
        }
        self.trust = {"trusted_publishers": self.publishers, "approved_packs": []}
        self.release("2.0.0")
        partitions = {
            k: {"sys_arch": a}
            for k, a in zip(
                ["cpu", "arm", "other"],
                ["linux_x86_64", "linux_aarch64", "linux_x86_64"],
            )
        }
        system = {
            "variables": {
                "flexserv_shared_resource_dir": str(root),
                "flexserv_user_resource_dir": str(root / "user"),
            },
            "partitions": partitions,
        }
        self.catalog = {
            "schema_version": 6,
            "site": {
                "id": "lab",
                "systems": {"cluster": system},
                "pack_trust": self.trust,
            },
        }
        self.write_site()
        self.args = argparse.Namespace(
            site_config=root / "catalog",
            site="lab",
            system="cluster",
            partitions="cpu,arm",
            site_overrides=None,
            activate=None,
            build_id=None,
            make_default=False,
        )
        for mock in [
            patch.object(install, "HERE", root),
            patch.dict(os.environ, PATH=str(root)),
            patch("subprocess.Popen", side_effect=AssertionError("No external calls")),
        ]:
            mock.start()
            self.addCleanup(mock.stop)

    def write_site(self):
        (self.root / "catalog").write_text(yaml.safe_dump(self.catalog))

    def seal(self):
        r = self.root
        files = [
            p
            for d in ("app", "bin", "scripts", "packs")
            for p in (r / d).rglob("*")
            if p.is_file()
        ]
        files += [
            r / item for item in ("BUILD.json", "flexserv-ui.zip", "flexserv-launch")
        ]
        (r / "integrity.json").write_text(
            json.dumps(
                {str(p.relative_to(r)): install.digest(p.read_bytes()) for p in files}
            )
        )

    def release(self, v, required="read", *, approve=True, changed=False):
        r = self.root
        with ZipFile(r / "flexserv-ui.zip", "w") as z:
            z.writestr("VERSION", v)
            z.writestr("UI_COMMIT", "a" * 40)
            z.writestr("index.html", f'data-version="{v}" "gateway":true')
            for asset in (
                "gateway-host.js",
                "gateway-components.js",
                "gateway-frame.js",
                "gateway-layers.css",
                "nsh.test.wasm",
            ):
                z.writestr(asset, "test")
        for ident in sorted(verified.OFFICIAL_IDS):
            base = ident.replace(".", "/") + "/"
            with ZipFile(r / f"packs/{ident}.zip", "w") as z:
                data = yaml.safe_dump(
                    {"runtime": {"requires": {"host": required}}}
                ).encode()
                settings = (
                    b"variables: {workers: 8}"
                    if changed and ident == "io.flexserv.model"
                    else b"variables: {workers: 4}"
                )
                payload = {"demo/toolset.yaml": data, "settings.yaml": settings}
                if ident == "io.flexserv.backend":
                    engine_version = v.split("-")[0]
                    for engine in ("vllm", "sglang"):
                        args = {"version": engine_version, "options": {"--" + engine: {}}}
                        payload[f"{engine}/conf/versions/{engine_version}.json"] = json.dumps(
                            {"arguments": args, "models": ["omit"]}
                        ).encode()
                if ident.startswith("io.flexserv.ui."):
                    payload[".skills/gateway-ui/workbench.json"] = b'{"name":"demo"}'
                raw = yaml.safe_dump(
                    {
                        "apiVersion": "fcs.flexserv.tacc/v2",
                        "kind": "Pack",
                        "id": ident,
                        "version": v.split("-")[0],
                        "publisher": "TACC",
                        "files": {
                            name: install.digest(item) for name, item in payload.items()
                        },
                    }
                ).encode()
                z.writestr(base + "pack.yaml", raw)
                z.writestr(base + "pack.sig", self.key.sign(raw))
                for name, item in payload.items():
                    z.writestr(base + name, item)
        self.packs = verified.inventory(r / "packs", self.publishers, v)
        (r / "BUILD.json").write_text(
            json.dumps(
                {
                    "version": v,
                    "ui_commit": "a" * 40,
                    "targets": {
                        platform: {"architecture": a, "elf_machine": m}
                        for platform, (a, m) in install.ARCH.items()
                    },
                    "packs": self.packs,
                }
            )
        )
        if approve:
            for record in self.packs.values():
                pin = {k: record[k] for k in ["id", "version", "publisher", "sha256"]}
                pin["ceiling"] = {"host": "read"}
                if pin not in self.trust["approved_packs"]:
                    self.trust["approved_packs"].append(pin)
            if hasattr(self, "catalog"):
                self.write_site()
        self.seal()

    def test_signed_engine_specs_follow_the_selected_build(self):
        install.install(self.args)
        self.release("2.1.0")
        install.install(self.args)
        for version in ("2.1.0", "2.0.0"):
            self.args.activate = version
            install.install(self.args)
            home = (self.system / "cpu/current").resolve()
            site = self.system / "sites" / home.name
            self.assertEqual((site / "site.yaml").resolve(), self.root / "catalog")
            for engine in ("vllm", "sglang"):
                spec = site / "program-specs" / (engine + ".json")
                self.assertEqual(json.loads(spec.read_bytes()), {
                    "version": version, "options": {"--" + engine: {}}
                })
        self.assertFalse((self.root / "program-specs").exists())

    def test_program_specs_refuse_a_mismatched_snapshot_before_activation(self):
        install.install(self.args)
        current = (self.system / "cpu/current").resolve()
        backend = dict(self.packs["io.flexserv.backend"])
        backend["files"] = dict(backend["files"])
        parser = next(path for path in backend["files"] if path.startswith("vllm/"))
        backend["files"][parser] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Modified vllm/"):
            install.stage_program_specs(self.root / "staged", current, self.root / "catalog", backend)
        self.assertEqual((self.system / "cpu/current").resolve(), current)

    def test_offline_upgrade_replacement_activation_and_rollback(self):
        install.install(self.args)
        current = self.system / "cpu/current"
        old = current.resolve()
        self.assertNotEqual(old, (self.system / "arm/current").resolve())
        self.assertFalse((self.system / "other").exists())
        self.release("2.1.0")
        install.install(self.args)
        self.assertEqual(old, current.resolve())
        self.args.activate = "2.1.0"
        install.install(self.args)
        new = current.resolve()
        self.assertNotEqual(new, old)
        self.args.partitions = "cpu"
        self.args.activate = None
        before = set(new.parent.iterdir())
        install.install(self.args)
        [replacement] = set(new.parent.iterdir()) - before
        self.assertEqual(new, current.resolve())
        self.assertEqual(new, (self.system / "cpu/versions/2.1.0").resolve())
        self.args.activate = "2.1.0"
        self.args.build_id = replacement.name
        install.install(self.args)
        self.assertEqual(replacement, current.resolve())
        self.args.activate = "2.0.0"
        self.args.build_id = None
        install.install(self.args)
        self.assertEqual(old, current.resolve())
        self.assertTrue(new.exists())

    def test_last_partition_failure_preserves_all_links(self):
        self.args.partitions = "cpu,missing"
        with self.assertRaisesRegex(ValueError, "missing"):
            install.install(self.args)
        self.assertFalse(self.system.exists())
        self.args.partitions = "cpu,arm"
        install.install(self.args)
        before = {p: p.readlink() for p in self.system.rglob("*") if p.is_symlink()}
        self.release("2.1.0")
        (self.root / "bin/flexserv-fcs-linux-arm64").write_bytes(b"wrong")
        self.seal()
        with self.assertRaisesRegex(ValueError, "binary"):
            install.install(self.args)
        self.assertEqual(
            before, {p: p.readlink() for p in self.system.rglob("*") if p.is_symlink()}
        )
        self.assertFalse(list((self.base / "installations/2.1.0").glob("*")))

    def test_signed_permission_expansion_rejected(self):
        self.release("2.0.0", "write")
        with self.assertRaisesRegex(ValueError, "Permission"):
            install.install(self.args)
        self.assertFalse(self.system.exists())

    def test_digest_changes_and_withdrawal_during_rollback(self):
        self.args.partitions = "cpu"
        self.args.site_overrides = self.root / "extra.yaml"
        self.args.site_overrides.write_text(
            "schema_version: 6\nsite_id: lab\npacks: {}\n"
        )
        before = (
            self.args.site_config.read_bytes(),
            self.args.site_overrides.read_bytes(),
        )
        install.install(self.args)
        current = self.system / "cpu/current"
        old = current.resolve()
        self.release("2.0.0-alpha1", approve=False)
        install.install(self.args)
        self.release("2.0.0-alpha2", changed=True, approve=False)
        with self.assertRaisesRegex(ValueError, "Exact approval"):
            install.install(self.args)
        self.assertEqual(
            before,
            (self.args.site_config.read_bytes(), self.args.site_overrides.read_bytes()),
        )
        self.assertFalse((old / "site").exists())
        self.assertEqual(old, current.resolve())
        self.release("2.0.0-alpha2", changed=True)
        self.assertEqual(len(verified.OFFICIAL_IDS) + 1, len(self.trust["approved_packs"]))
        model_pins = [p for p in self.trust["approved_packs"] if p["id"] == "io.flexserv.model"]
        self.assertEqual(len({pin["sha256"] for pin in model_pins}), 2)
        install.install(self.args)
        for version in ["2.0.0-alpha2", "2.0.0", "2.0.0-alpha2"]:
            self.args.activate = version
            install.install(self.args)
            self.assertEqual(version, current.resolve().parent.name)
        approved = self.trust["approved_packs"]
        approved.remove(next(p for p in approved if p["id"] == "io.flexserv.model"))
        self.write_site()
        self.args.activate = "2.0.0"
        with self.assertRaisesRegex(ValueError, "Exact approval"):
            install.install(self.args)
        self.assertEqual("2.0.0-alpha2", current.resolve().parent.name)

    def test_publisher_requires_scope_and_respects_exact_pins(self):
        self.args.partitions = "cpu"
        self.trust["approval"] = "publisher"
        self.trust["approved_packs"] = []
        self.write_site()
        install.install(self.args)
        self.release("2.1.0", changed=True, approve=False)
        install.install(self.args)
        self.trust["approved_packs"].append(
            {
                "id": "io.flexserv.model",
                "publisher": "TACC",
                "version": "2.0.0",
                "sha256": "0" * 64,
                "ceiling": {},
            }
        )
        self.write_site()
        with self.assertRaisesRegex(ValueError, "Exact approval"):
            install.install(self.args)
        self.trust["approved_packs"] = []
        self.publishers["TACC"]["namespaces"] = ["io.flexserv.*", "io.tapis.extra"]
        self.write_site()
        with self.assertRaisesRegex(ValueError, "Namespace approval"):
            install.install(self.args)

    def test_interrupted_switch_restores_previous_snapshot(self):
        import fcntl
        import threading
        from concurrent.futures import ThreadPoolExecutor

        install.install(self.args)
        old = (self.base / ".active").resolve()
        self.release("2.1.0")
        install.install(self.args)
        original = (self.base / ".active").resolve()
        self.args.activate = "2.1.0"
        started = threading.Event()

        def reader():
            with (self.base / ".lock").open() as lock:
                started.set()
                fcntl.flock(lock, fcntl.LOCK_SH)
                return [
                    (self.system / part / "current").resolve().parent.name
                    for part in ("cpu", "arm")
                ]

        def fault(*_):
            nonlocal future
            future = pool.submit(reader)
            self.assertTrue(started.wait(5))
            self.assertFalse(future.done())
            raise RuntimeError("activation interrupted")

        future = None
        with (
            ThreadPoolExecutor() as pool,
            patch.object(install, "verify_selection", side_effect=fault),
        ):
            with self.assertRaisesRegex(RuntimeError, "activation interrupted"):
                install.install(self.args)
            self.assertEqual(future.result(timeout=5), ["2.0.0", "2.0.0"])
        self.assertTrue(old.exists())
        self.assertEqual((self.base / ".active").resolve(), original)
        with (
            patch.object(
                install, "verify_selection", side_effect=RuntimeError("crash")
            ),
            patch.object(
                install, "recover", side_effect=RuntimeError("restart required")
            ),
            self.assertRaisesRegex(RuntimeError, "restart required"),
        ):
            install.install(self.args)
        self.assertTrue((self.base / ".journal").exists())
        with self.assertRaisesRegex(ValueError, "Recovered"):
            install.install(self.args)
        self.assertEqual((self.base / ".active").resolve(), original)
        self.assertFalse((self.base / ".journal").exists())

    def test_no_residue_after_first_switch_failure_and_invalid_inputs(self):
        with (
            patch.object(
                install, "verify_selection", side_effect=ValueError("post-switch")
            ),
            self.assertRaisesRegex(ValueError, "post-switch"),
        ):
            install.install(self.args)
        for path in ("systems", "bin", ".active", ".journal"):
            self.assertFalse(os.path.lexists(self.base / path))
        self.assertFalse(list((self.base / "installations/2.0.0").glob("*")))
        with (
            patch.object(
                install.shutil, "disk_usage", return_value=argparse.Namespace(free=0)
            ),
            self.assertRaisesRegex(ValueError, "free space"),
        ):
            install.install(self.args)
        self.args.partitions = "cpu,cpu"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            install.install(self.args)
        self.args.site_config.write_text("schema_version: 6\nschema_version: 6\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            install.install(self.args)

    def test_nondefault_replacement_and_shared_build(self):
        self.args.partitions = "cpu,other"
        install.install(self.args)
        current = self.system / "cpu/current"
        default = current.resolve()
        self.assertEqual(default, (self.system / "other/current").resolve())
        self.release("2.1.0")
        install.install(self.args)
        link = self.system / "cpu/versions/2.1.0"
        old = link.resolve()
        self.args.partitions = "cpu"
        install.install(self.args)
        [replacement] = set(old.parent.iterdir()) - {old}
        self.args.activate = "2.1.0"
        self.args.build_id = replacement.name
        install.install(self.args)
        self.assertEqual(current.resolve(), default)
        self.assertEqual(link.resolve(), replacement)
        self.assertEqual((self.system / "other/versions/2.1.0").resolve(), old)

    def test_substituted_archive_and_signed_settings_tamper(self):
        path = self.root / "packs/io.flexserv.model.zip"
        with ZipFile(path, "a") as z:
            z.comment = b"repacked"
        self.seal()
        with self.assertRaisesRegex(ValueError, "release inventory mismatch"):
            install.install(self.args)
        with ZipFile(path) as z:
            members = {n: z.read(n) for n in z.namelist()}
        with ZipFile(path, "w") as z:
            for name, data in members.items():
                z.writestr(
                    name, b"variables: {}" if name.endswith("settings.yaml") else data
                )
        self.seal()
        with self.assertRaisesRegex(ValueError, "Modified settings.yaml"):
            install.install(self.args)

    def test_local_assembly_verifies_both_archives_and_installs(self):
        import shutil

        repo = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo / "scripts"))
        self.addCleanup(sys.path.remove, str(repo / "scripts"))
        from download_component_releases import COMPONENTS
        from rehearse_site_bundle import rehearse

        inputs = self.root / "components"
        out = self.root / "rehearsal"
        version = "2.0.0"
        for component, (repository, _) in COMPONENTS.items():
            folder = inputs / component
            folder.mkdir(parents=True)
            info = {
                "version": version,
                "commit": "f" * 40,
                "repository": repository,
                "run": "local" if component == "pack" else "123",
            }
            (folder / "release.json").write_text(json.dumps(info))
            if component == "pack":
                records = {}
                for pack in self.packs.values():
                    name = pack["archive"]
                    records[name] = {
                        key: pack[key] for key in ("id", "version", "publisher")
                    }
                    shutil.copyfile(self.root / "packs" / name, folder / name)
                    (folder / (name + ".sha256")).write_text(
                        f"{pack['zip_sha256']}  {name}\n"
                    )
                (folder / "pack-source.json").write_text(
                    json.dumps(dict(**info, packs=records))
                )
            else:
                for path in (self.root / "bin").iterdir():
                    if path.name.startswith("flexserv-gateway") == (
                        component == "gateway"
                    ):
                        shutil.copyfile(path, folder / path.name)
                if component == "gateway":
                    shutil.copyfile(
                        self.root / "flexserv-ui.zip", folder / "flexserv-ui.zip"
                    )
            lines = [
                f"{install.digest(p.read_bytes())}  {p.name}\n"
                for p in folder.iterdir()
            ]
            (folder / "release-assets.sha256").write_text("".join(lines))
        pub = self.publishers["TACC"]["ed25519"]
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(repo)
        rehearse(inputs, version, out, pub, "a" * 40)
        record = install.metadata(out / "rehearsal.json")
        self.assertTrue(record["rehearsal"])
        self.assertEqual(record["components"]["pack"]["run"], "local")
        self.assertEqual(len(record["archives"]), 2)
        self.assertEqual(len(record["packs"]), 6)
        self.assertEqual(set(record["packs"]), {
            "io.flexserv.model", "io.flexserv.backend", "io.tapis",
            "io.flexserv.ui.inference", "io.flexserv.ui.cluster", "io.flexserv.ui.tools",
        })
        self.assertEqual(record["ui_commit"], "a" * 40)
        repeat = self.root / "repeat"
        rehearse(inputs, version, repeat, pub, "a" * 40)
        for name in ("FlexServ-install.zip", "Tapis-FlexServ.zip"):
            self.assertEqual((out / name).read_bytes(), (repeat / name).read_bytes())
        extracted = self.root / "extracted"
        with ZipFile(out / "FlexServ-install.zip") as z:
            self.assertEqual(
                z.read("flexserv-ui.zip"),
                (inputs / "gateway/flexserv-ui.zip").read_bytes(),
            )
            self.assertEqual(
                {n for n in z.namelist() if n.endswith(".zip")},
                {"flexserv-ui.zip"}
                | {"packs/" + p["archive"] for p in self.packs.values()},
            )
            for executable in ("flexserv-launch", "app/run_flexserv.sh", "install.py"):
                self.assertTrue(z.getinfo(executable).external_attr >> 16 & 0o111)
            self.assertFalse(any(n.endswith(".yaml") for n in z.namelist()))
            z.extractall(extracted)
        with ZipFile(out / "Tapis-FlexServ.zip") as z:
            self.assertEqual(
                {"tapisjob.manifest", "app/run_flexserv.sh"}, set(z.namelist())
            )
            self.assertTrue(
                z.getinfo("app/run_flexserv.sh").external_attr >> 16 & 0o111
            )
        with patch.object(install, "HERE", extracted):
            install.install(self.args)
        with ZipFile(inputs / "gateway/flexserv-ui.zip") as z:
            for name in z.namelist():
                self.assertEqual(
                    (self.system / "cpu/current/ui" / name).read_bytes(), z.read(name)
                )
        (inputs / "gateway/flexserv-ui.zip").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inventory"):
            rehearse(inputs, version, self.root / "bad", pub, "a" * 40)

    def test_duplicate_ids_bad_signatures_and_unsigned_members(self):
        import shutil

        path = self.root / "packs/io.flexserv.model.zip"
        extra = path.with_name("different.zip")
        shutil.copyfile(path, extra)
        with self.assertRaisesRegex(ValueError, "Repeated pack"):
            verified.inventory(path.parent, self.publishers, "2.0.0")
        extra.unlink()
        with ZipFile(path) as z:
            members = {name: z.read(name) for name in z.namelist()}
        prefix = "io/flexserv/model/"
        with ZipFile(path, "w") as z:
            for name, data in members.items():
                z.writestr(name, b"0" * 64 if name.endswith("/pack.sig") else data)
        self.seal()
        with self.assertRaisesRegex(ValueError, "InvalidSignature"):
            install.install(self.args)
        with ZipFile(path, "w") as z:
            for name, data in members.items():
                z.writestr(name, data)
            z.writestr(prefix + "extra.txt", "unsigned")
        self.seal()
        with self.assertRaisesRegex(ValueError, "Unsigned or missing entries"):
            install.install(self.args)

    def test_ui_pack_metadata_uses_the_signed_namespace(self):
        path = self.root / "packs/io.flexserv.ui.tools.zip"
        key = "io/flexserv/ui/tools/.skills/gateway-ui/workbench.json"
        with ZipFile(path) as z:
            members = {name: z.read(name) for name in z.namelist()}
        self.assertIn(key, members)
        with ZipFile(path, "w") as z:
            for name, data in members.items():
                z.writestr(name, b"{}" if name == key else data)
        with self.assertRaisesRegex(ValueError, "Modified .skills/gateway-ui/"):
            verified.inventory(path.parent, self.publishers, "2.0.0")

    def test_gateway_ui_checks_version_connection_and_assets(self):
        path = self.root / "flexserv-ui.zip"
        with ZipFile(path) as z:
            members = {name: z.read(name) for name in z.namelist()}
        for member, value, reason in [
            ("VERSION", b"2.1.0", "Wrong UI version"),
            ("UI_COMMIT", b"unknown", "Invalid UI revision"),
            ("index.html", b"offline", "Expected connected Gateway UI"),
            ("gateway-layers.css", b"", "Empty UI asset"),
            ("nsh.test.wasm", b"", "Missing Native Shell runtime"),
        ]:
            with self.subTest(member=member):
                with ZipFile(path, "w") as z:
                    for name, data in members.items():
                        z.writestr(name, value if name == member else data)
                self.seal()
                with self.assertRaisesRegex(ValueError, reason):
                    install.install(self.args)

    def test_archive_paths_and_links_rejected_before_extraction(self):
        link = ZipInfo("link")
        link.external_attr = 0o120777 << 16
        for entry in ["../escape", "/absolute", "foo/../bar", link]:
            with self.subTest(entry=entry):
                path = self.root / "unsafe.zip"
                with ZipFile(path, "w") as z:
                    z.writestr(entry, b"unsafe")
                with (
                    ZipFile(path) as z,
                    self.assertRaisesRegex(ValueError, "Unsafe archive entry"),
                ):
                    verified.checked_files(z)
