"""Offline multi-partition checks, with no scheduler or Linux executable required."""

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "site_release"))
import install


class Site(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        self.base = root / "software/flexserv"
        self.system = self.base / "systems/cluster"
        for folder in ["scripts", "app", "bin", "packs", "policy"]:
            (root / folder).mkdir()
        for filename in ("site_config.yaml", "connections.yaml"):
            (root / "policy" / filename).write_text("{}")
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
        policy = {
            "trusted_publishers": {"site": {"ed25519": pub}},
            "packs": [dict(id="test", publisher="site", ceiling={"host": "read"})],
        }
        (root / "policy/packs.yaml").write_text(yaml.safe_dump(policy))
        self.release("2.0.0")
        partitions = {
            k: {"sys_arch": a}
            for k, a in zip(
                ["cpu", "arm", "other"],
                ["linux_x86_64", "linux_aarch64", "linux_x86_64"],
            )
        }
        system = dict(flexserv_shared_resource_dir=str(root), partitions=partitions)
        (root / "catalog").write_text(
            yaml.safe_dump(
                dict(
                    schema_version=5,
                    sites=[dict(site="lab", systems=dict(cluster=system))],
                )
            )
        )
        self.args = argparse.Namespace(
            site_config=root / "catalog",
            site="lab",
            system="cluster",
            partitions="cpu,arm",
            fcs_site=root / "policy",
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

    def release(self, v, required="read"):
        r = self.root
        (r / "BUILD.json").write_text(json.dumps(dict(version=v, ui_commit="a" * 40)))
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
        with ZipFile(r / "packs/test.zip", "w") as z:
            data = yaml.safe_dump(
                dict(runtime=dict(requires=dict(host=required)))
            ).encode()
            raw = yaml.safe_dump(
                dict(
                    id="test",
                    version=v,
                    publisher="site",
                    files={"demo/tool.yaml": install.digest(data)},
                )
            ).encode()
            z.writestr("test/pack.yaml", raw)
            z.writestr("test/pack.sig", self.key.sign(raw))
            z.writestr("test/demo/tool.yaml", data)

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
