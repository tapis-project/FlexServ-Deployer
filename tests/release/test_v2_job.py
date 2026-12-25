"""Check the 2.0 job contract without a scheduler, network or real credentials."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest

import jsonschema

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "hpc_archive/scripts"


class Job(unittest.TestCase):
    def test_plain_app_reserves_decisions_input_without_starting_a_model(self):
        app = json.loads((ROOT / "tapis_def/2.0.0/app.json").read_text())
        schema = json.loads((ROOT / "tapis_def/2.0.0/app.schema.json").read_text())
        jsonschema.validate(app, schema)
        self.assertEqual((app["version"], app["runtime"], app["jobType"]), ("2.0.0", "ZIP", "BATCH"))
        self.assertTrue(app["containerImage"].endswith("/v2.0.0/Tapis-FlexServ.zip"))
        job = app["jobAttributes"]
        self.assertEqual(job["archiveMode"], "NEVER")
        decisions, = job["fileInputs"]
        self.assertEqual((decisions["name"], decisions["targetPath"], decisions["inputMode"]),
                         ("decisions", "decisions.json", "OPTIONAL"))
        variables = job["parameterSet"]["envVariables"]
        values = {item["key"]: item["value"] for item in variables}
        self.assertEqual(len(values), len(variables))
        self.assertEqual(values["FLEXSERV_BACKEND"], "auto")
        self.assertEqual(values["FLEXSERV_MODEL_ID"], "")
        self.assertEqual(values["FLEXSERV_DECISIONS_FILE"], "")
        self.assertNotIn("FLEXSERV_TRUST_REMOTE_CODE", values)
        self.assertNotIn("PACK_TO_LOAD", values)

    def test_https_default_and_no_ambient_code_authority(self):
        shell = 'source "$1"; [[ $ENABLE_HTTPS == 1 && ! -v FLEXSERV_TRUST_REMOTE_CODE ]]'
        subprocess.run(["bash", "-euc", shell, "job", SCRIPTS / "flexserv.env"], check=True,
                       env={"HOST_TYPE": "test", "SLURM_JOB_PARTITION": "cpu", "USER": "fixture",
                            "FLEXSERV_TRUST_REMOTE_CODE": "true"})

    def test_access_is_private_and_never_follows_a_link(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            access = directory / "flexserv_access_info.txt"
            other = directory / "other"
            other.write_text("unchanged")
            access.symlink_to(other)
            token, admin = (secrets.token_hex(20) for _ in range(2))
            url = "https://localhost:8443"
            command = 'umask 022; source "$1"; publish_access_info'
            result = subprocess.run(["bash", "-euc", command, "job", SCRIPTS / "tunnel.sh"],
                                    env=dict(os.environ, FLEXSERV_JOB_DIR=work,
                                             FLEXSERV_ACCESS_URL=url, RAND_TOKEN=token,
                                             FLEXSERV_ADMIN_SECRET=admin),
                                    capture_output=True, text=True, check=True)
            self.assertFalse(access.is_symlink())
            self.assertEqual(other.read_text(), "unchanged")
            self.assertEqual(access.stat().st_mode & 0o777, 0o600)
            for value in (token, admin):
                self.assertTrue(value in access.read_text())
                self.assertFalse(value in result.stdout + result.stderr)
            self.assertIn(url, access.read_text())

    def test_no_legacy_route_even_with_an_ambient_model(self):
        code = (SCRIPTS / "job-launch.jq").read_text()
        self.assertNotIn("routing", code)
        self.assertNotIn("io.flexserv.deployments", code)
