"""Exercise release decisions without credentials, network or GitHub writes."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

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
                z.writestr("file", "ok")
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
        repo = dict(full_name=c.repo)
        source = dict(
            repository=repo,
            head_repository=repo,
            event="workflow_dispatch",
            conclusion="success",
            run_attempt=1,
            head_sha=c.identity["commit"],
            path=".github/workflows/release.yml",
        )
        c.api = lambda path: source if path.startswith("actions/") else []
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
        self.c.api = lambda path: [dict(ref="refs/tags/v2.0.0")]
        with self.assertRaisesRegex(SystemExit, "cannot be reused"):
            self.c.validate()
