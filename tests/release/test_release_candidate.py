"""Exercise release decisions without credentials, network or GitHub writes."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/release_candidate.py"


class Candidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(
            os.environ,
            RELEASE_VERSION="2.0.0",
            GITHUB_REPOSITORY="tapis-project/FlexServ-Deployer",
            GITHUB_WORKFLOW_REF="tapis-project/FlexServ-Deployer/.github/workflows/release.yml@refs/heads/feature/vscode_ui",
            GITHUB_SHA="a" * 40,
            GITHUB_RUN_ID="100",
            PUBLISH="false",
            SOURCE_RUN_ID="",
            SKIP="false",
            REASON="",
        )
        env.start()
        self.addCleanup(env.stop)
        spec = importlib.util.spec_from_file_location("candidate", SCRIPT)
        self.c = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.c)
        self.c.root = Path(tmp.name)
        for name in ["FlexServ-install.zip", "Tapis-FlexServ.zip"]:
            with zipfile.ZipFile(self.c.root / name, "w") as z:
                if name == "FlexServ-install.zip":
                    z.writestr(
                        "BUILD.json",
                        json.dumps(
                            {
                                "commit": "a" * 40,
                                "version": "2.0.0",
                                "run": "100",
                                "rehearsal": False,
                            }
                        ),
                    )
                else:
                    info = zipfile.ZipInfo("app/run_flexserv.sh")
                    info.external_attr = 0o755 << 16
                    z.writestr(info, "#!/usr/bin/env bash")
        self.c.seal(True)

    def test_skip_reason_and_integrity(self):
        self.c.env.update(SKIP="true", REASON="  ")
        with self.assertRaisesRegex(SystemExit, "skip_reason"):
            self.c.validate()
        self.c.env["REASON"] = "cluster unavailable"
        self.c.validate()
        self.c.seal(False)
        with zipfile.ZipFile(self.c.root / "FlexServ-install.zip", "a") as z:
            z.writestr("extra", "tampered")
        with self.assertRaisesRegex(SystemExit, "hash mismatch"):
            self.c.seal(False)

    def test_promote_only_matching_successful_build(self):
        c = self.c
        c.source = "100"
        c.env["PUBLISH"] = "true"
        repo = {"full_name": c.repo}
        source = {
            "repository": repo,
            "head_repository": repo,
            "event": "workflow_dispatch",
            "conclusion": "success",
            "run_attempt": 1,
            "head_sha": c.identity["commit"],
            "path": ".github/workflows/release.yml",
        }
        artifact = {"expired": False}
        c.api = lambda path: (
            {"artifacts": [artifact]}
            if "/artifacts?" in path
            else (source if path.startswith("actions/") else [])
        )
        with (
            patch.dict(artifact, expired=True),
            self.assertRaisesRegex(SystemExit, "expired"),
        ):
            c.validate()
        c.validate()
        c.seal(False)
        for key, value in [
            ("run_attempt", 2),
            ("conclusion", "failure"),
            ("path", "other.yml"),
            ("head_sha", "b" * 40),
        ]:
            with patch.dict(source, {key: value}), self.assertRaises(SystemExit):
                c.validate()
        c.identity["version"] = "2.0.1"
        with self.assertRaisesRegex(SystemExit, "Wrong release"):
            c.seal(False)

    def test_refuse_published_tag(self):
        self.c.env["PUBLISH"] = "true"
        self.c.api = lambda path: [{"ref": "refs/tags/v2.0.0"}]
        with self.assertRaisesRegex(SystemExit, "cannot be reused"):
            self.c.validate()

    def test_partial_release_only_adds_missing_identical_assets(self):
        c = self.c
        assets = [
            {
                "name": p.name,
                "digest": "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in c.root.iterdir()
        ]
        release = {"assets": assets[:-1]}
        self.assertEqual(
            c.verify_uploaded(release, complete=False),
            [str(c.root / assets[-1]["name"])],
        )
        with self.assertRaisesRegex(SystemExit, "Incomplete"):
            c.verify_uploaded(release, complete=True)
        release["assets"] = assets
        self.assertEqual([], c.verify_uploaded(release, complete=True))
        release["assets"][0]["digest"] = "sha256:" + "f" * 64
        with self.assertRaisesRegex(SystemExit, "differs"):
            c.verify_uploaded(release, complete=False)

    def test_rehearsal_cannot_be_sealed(self):
        with zipfile.ZipFile(self.c.root / "FlexServ-install.zip", "w") as z:
            z.writestr("BUILD.json", '{"rehearsal":true}')
        with self.assertRaisesRegex(SystemExit, "rehearsal"):
            self.c.seal(True)

    def test_stable_requires_integration_or_an_explicit_skip(self):
        self.c.env.update(PUBLISH="true", GITHUB_ACTOR="operator")
        self.c.api = lambda path: []
        with patch("subprocess.run") as publish:
            with self.assertRaisesRegex(SystemExit, "requires successful integration"):
                self.c.publish()
            self.c.env.update(SKIP="true", REASON=" ")
            with self.assertRaisesRegex(SystemExit, "skip_reason"):
                self.c.publish()
            publish.assert_not_called()
            self.c.env["REASON"] = "approved site maintenance"
            with patch.object(self.c, "verify_uploaded"):
                self.c.publish()
            args = publish.call_args.args[0]
            notes = args[args.index("--notes") + 1]
            self.assertIn("operator", notes)
            self.assertIn("approved site maintenance", notes)
            self.c.env.update(SKIP="false", INTEGRATION_RESULT="success")
            with patch.object(self.c, "verify_uploaded"):
                self.c.publish()
            self.assertEqual(2, publish.call_count)
