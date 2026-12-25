"""Pass optional deployment decisions only to Gateway in the job's real working directory."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import jsonschema

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "hpc_archive/scripts/launch-flexserv.sh"


class Unattended(unittest.TestCase):
    def configure(self, folder, **settings):
        env = {"PATH": "/usr/bin:/bin", "USER": "fixture", "SLURM_JOB_PARTITION": "cpu",
               "HOST_TYPE": "test", "FLEXSERV_JOB_DIR": str(folder / "job"), **settings}
        shell = '''
source "$1"
source "$2"
prepare_deployment
jq -cn '[env.FLEXSERV_MODEL_ID,env.FLEXSERV_BACKEND,env.FLEXSERV_DECISIONS_FILE,
         env.FLEXSERV_OWNER,env.MCP_PRINCIPAL]'
'''
        return subprocess.run(["bash", "-euc", shell, "job", SCRIPT, SCRIPT.parent / "flexserv.env"],
                              env=env, text=True, capture_output=True)

    def test_model_and_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = self.configure(Path(tmp), FLEXSERV_MODEL_ID="group/model@rev", FLEXSERV_OWNER="alice")
            self.assertEqual(response.returncode, 0, response.stderr)
            self.assertEqual(json.loads(response.stdout),
                             ["group/model@rev", "auto", None, "alice", "alice"])

    def test_saved_file_wins_and_does_not_leak_model_or_file_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "job").mkdir()
            decisions = folder / "my decisions.yaml"
            decisions.write_text("request: {model_id: group/private}")
            response = self.configure(folder, FLEXSERV_MODEL_ID="ignored-model", FLEXSERV_BACKEND="ignored",
                                      FLEXSERV_DECISIONS_FILE=decisions.name, MCP_PRINCIPAL="caller")
            self.assertEqual(response.returncode, 0, response.stderr)
            self.assertEqual(json.loads(response.stdout),
                             [None, None, str(decisions), "caller", "caller"])
            self.assertIn("ignored", response.stderr)
            self.assertNotIn("group/private", response.stderr)
            self.assertNotIn("ignored-model", response.stderr)

    def test_unsupported_engine_or_unreadable_file_fails_before_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for parameters in ({"FLEXSERV_BACKEND": "other", "FLEXSERV_MODEL_ID": "org/model"},
                               {"FLEXSERV_DECISIONS_FILE": "missing.yaml"}):
                self.assertNotEqual(self.configure(folder, **parameters).returncode, 0)

    def test_job_without_options_keeps_the_browser_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.configure(Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [None, None, None, "fixture", "fixture"])

    def test_app_has_optional_unattended_inputs(self):
        definition = ROOT / "tapis_def/2.1.0"
        app = json.loads((definition / "app.json").read_text())
        schema = json.loads((definition / "app.schema.json").read_text())
        jsonschema.validate(app, schema)
        self.assertEqual(app["version"], "2.1.0")
        attributes = app["jobAttributes"]
        self.assertEqual(attributes["fileInputs"][0]["targetPath"], "decisions.json")
        variables = {v["key"]: v["value"] for v in attributes["parameterSet"]["envVariables"]}
        self.assertEqual(variables["FLEXSERV_VERSION"], app["version"])
        self.assertEqual(variables["FLEXSERV_BACKEND"], "auto")
        self.assertEqual(variables["FLEXSERV_MODEL_ID"], "")
        self.assertEqual(variables["FLEXSERV_DECISIONS_FILE"], "")
