"""Exercise the installed entry script with a local scheduler and Gateway stand-ins."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ARCHIVE = Path(__file__).resolve().parents[2] / "hpc_archive"


def executable(path, body):
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o700)


class LocalJob(unittest.TestCase):
    def test_scheduler_publishes_credentials_only_after_https_readiness(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            scripts = root / "scripts"
            shutil.copytree(ARCHIVE / "scripts", scripts)
            (root / "runtime").mkdir()
            (root / "logs").mkdir()
            (root / "private").mkdir()
            (root / ".tap").mkdir()
            (root / ".tap/.123").write_text(str(root / "cert"))
            (root / "cert").touch()
            (root / "tap_functions").touch()
            pin = {"id": "io.flexserv.backend", "version": "2.0.0",
                   "sha256": "a" * 64, "publisher_pub": "b" * 43}
            (root / "runtime/packs.json").write_text(json.dumps({
                "packs": [{"pin": pin}], "visible_tools": ["io.flexserv.backend.vllm.observe"]}))
            (scripts / "start-installed.sh").write_text('''
install_flexserv() {
    export GATEWAY_BIN="$HOME/gateway" FLEXSERV_USER_ROOT="$HOME/private"
    export PRI_MODEL_REPO="$HOME/private/models" PUB_MODEL_REPO="$HOME/shared/models"
}
''')
            executable(root / "scontrol", '''
case "$2" in
    hostnames) echo localhost ;;
    job) date -u -d '+10 minutes' '+EndTime=%Y-%m-%dT%H:%M:%S' ;;
    *) exit 1 ;;
esac
''')
            executable(root / "gateway", '''
[[ "$*" == *"--cert $HOME/cert --key $HOME/cert"* ]]
[[ "$*" != *"--allow-insecure-public-http"* ]]
[[ ! -v FLEXSERV_TRUST_REMOTE_CODE ]]
[[ $FLEXSERV_MODEL_ID == example/requested && $FLEXSERV_BACKEND == auto ]]
[[ $FLEXSERV_OWNER == local && $MCP_PRINCIPAL == local ]]
[[ -n $FLEXSERV_ADMIN_SECRET && -n $FLEXSERV_TOKEN ]]
jq -e 'has("routing") | not' "$FLEXSERV_RUNTIME/job-launch.json" > /dev/null
touch "$FLEXSERV_RUNTIME/config-ready.json"
exec sleep 15
''')
            executable(root / "srun", '''
[[ ! -v FLEXSERV_ADMIN_SECRET && ! -v RAND_TOKEN && ! -v FLEXSERV_TOKEN ]]
[[ ! -v FLEXSERV_MODEL_ID && ! -v FLEXSERV_BACKEND && ! -v FLEXSERV_DECISIONS_FILE ]]
[[ ! -e "$HOME/flexserv_access_info.txt" ]]
touch "$FLEXSERV_RUNTIME/ready.json"
for _ in {1..50}; do
    if [[ -s "$HOME/flexserv_access_info.txt" ]]; then exit 0; fi
    sleep 0.1
done
exit 1
''')
            env = dict(PATH=str(root) + ":" + os.environ["PATH"], HOME=work, USER="local",
                       FLEXSERV_HOME=work, FLEXSERV_JOB_DIR=work, FLEXSERV_SITE="template",
                       HOST_TYPE="cpu", TAP_FUNCTIONS=str(root / "tap_functions"),
                       FLEXSERV_TRUST_REMOTE_CODE="true", FLEXSERV_MODEL_ID="example/requested",
                       SLURM_JOB_ID="123", SLURM_JOB_NODELIST="localhost",
                       SLURMD_NODENAME="localhost", SLURM_JOB_PARTITION="normal",
                       STARTUP_TIMEOUT_SECONDS="5", GATEWAY_BIND_HOST="127.0.0.1")
            result = subprocess.run(["bash", ARCHIVE / "app/run_flexserv.sh"], env=env,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0)
            access = root / "flexserv_access_info.txt"
            self.assertEqual(access.stat().st_mode & 0o777, 0o600)
            url, token, admin = access.read_text().splitlines()
            self.assertEqual(url, "FlexServ URL: https://127.0.0.1:8000")
            for line in (token, admin):
                credential = line.split(": ", 1)[1]
                self.assertEqual(len(credential), 64)
                self.assertFalse(credential in result.stdout + result.stderr)
