"""Verify Slurm consumes the FCS-prepared Pack snapshot without shell parsing YAML."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'hpc_archive/scripts/runtime.sh'
LAUNCH = ROOT / 'hpc_archive/scripts/launch-flexserv.sh'


class PackRuntime(unittest.TestCase):
    def prepare_fixture(self, root):
        (root / 'tmp').mkdir(); (root / 'runtime').mkdir(); (root / 'bin').mkdir()
        tag = root / 'pack-tag.txt'; tag.write_text('v2.0.0\n')
        server = root / 'bin/fcs'
        (root / 'installation.yaml').write_text(json.dumps({'platform': {'sys_arch': 'linux_' + os.uname().machine}}))
        server.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == pack && "$2" == prepare && "$4" == --site && "$5" == "$FLEXSERV_JOB_DIR/site.yaml" ]] || exit 2
cp "$3" "$TRACE"
[[ ${FAIL_FCS:-0} == 0 ]] || { echo 'fixture preparation failed' >&2; exit 1; }
jq -n --slurpfile request "$3" '
  $request[0] as $r | {release_tag:$r.release_tag,
  packs:[range(0;($r.selections|length)) as $i | {name:("item-"+($i|tostring)+".zip"),
    path:($r.output_dir+"/item-"+($i|tostring)+".zip"),source:"local",
    pin:{id:("io.item"+($i|tostring)),version:"2.0.0",sha256:("a"*64),publisher_pub:("b"*43)},
    checksums_sha256:("a"*64),zip_sha256:("b"*64)}],visible_tools:["io.example.visible"]}'
'''); server.chmod(0o700)
        return server

    def call_prepare(self, root, server, selection=None, fail=False):
        env = dict(os.environ, FLEXSERV_JOB_DIR=str(root), FCS_BIN=str(server), FLEXSERV_SITE_CONFIG_FILE=str(root/"site.yaml"), TRACE=str(root / 'trace'),
                   FAIL_FCS='1' if fail else '0')
        if selection is None:
            selection = ['/site/packs/model.zip', '/site/packs/tapis.zip']
        command = 'source "$(dirname "$1")/common.sh"; source "$1"; shift; prepare_selected_packs "$@"'
        return subprocess.run(['bash', '-euc', command, 'test', str(RUNTIME), *selection],
                              env=env, capture_output=True, text=True)

    def test_installed_paths_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = self.prepare_fixture(root)
            selection = ['/site/local path.zip', '/site/one;two.zip']
            result = self.call_prepare(root, server, selection)
            self.assertEqual(result.returncode, 0, result.stderr)
            request = json.loads((root / 'trace').read_text())
            manifest = json.loads((root / 'runtime/packs.json').read_text())
            self.assertEqual(request['selections'], selection)
            self.assertEqual(manifest['release_tag'], 'v2.0.0')
            self.assertEqual(len(manifest['packs']), 2)
            self.assertEqual(manifest['visible_tools'], ['io.example.visible'])
            self.assertEqual((root / 'runtime/packs.json').stat().st_mode & 0o777, 0o600)
            self.assertFalse(list((root / 'tmp').glob('pack-select.*')))

    def test_invalid_selection_and_failed_preparation_do_not_publish_manifest(self):
        for selection, fail in [([], False), (['a.zip'], False), (['/a.zip', ''], False), (['/a.zip'], True)]:
            with self.subTest(selection=selection, fail=fail), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); server = self.prepare_fixture(root)
                result = self.call_prepare(root, server, selection, fail)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((root / 'runtime/packs.json').exists())
                self.assertFalse(list((root / 'tmp').glob('pack-select.*')))

    def test_protected_job_config_preserves_pack_order_and_release_visibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); server = self.prepare_fixture(root)
            result = self.call_prepare(root, server)
            self.assertEqual(result.returncode, 0, result.stderr)
            (root / 'scripts').mkdir()
            shutil.copyfile(ROOT / 'hpc_archive/scripts/job-launch.jq', root / 'scripts/job-launch.jq')
            run = root / 'runtime/run-fixture'; run.mkdir()
            (run / 'nodes.txt').write_text('node-a\nnode-b\n')
            shell = '''source "$1"; scontrol(){ printf 'EndTime=%s\\n' "$END_TIME"; }; prepare_job_config'''
            import datetime
            end = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%S')
            env = dict(os.environ, FLEXSERV_JOB_DIR=str(root), FLEXSERV_RUNTIME=str(run),
                       FLEXSERV_USER_ROOT=str(root), FLEXSERV_RUN_ID='run-fixture', SLURM_JOB_ID='123', END_TIME=end,
                       STARTUP_TIMEOUT_SECONDS='30', MCP_PRINCIPAL='fixture')
            env.pop('FLEXSERV_MODEL_ID', None); env.pop('FCS_VLLM_API_KEY', None)
            result = subprocess.run(['bash', '-euc', shell, 'test', str(LAUNCH)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads((run / 'job-launch.json').read_text())
            packs = json.loads((root / 'runtime/packs.json').read_text())['packs']
            self.assertEqual(config['packs'], [item['pin'] for item in packs])
            self.assertNotIn('fcs_arguments', config)
            self.assertEqual(config['fae_host'], 'node-a')
            self.assertEqual(config['fcs_port'], 18200)
            allowed = config['mcp']['callers'][0]['allowed_tools']
            self.assertIn('io.example.visible', allowed)
            self.assertIn('gateway.operations.status', allowed)
            self.assertNotIn('io.example.hidden', allowed)

    def test_worker_passes_host_pins_and_removes_ambient_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); server = self.prepare_fixture(root)
            result = self.call_prepare(root, server)
            self.assertEqual(result.returncode, 0, result.stderr)
            (root / 'scripts').mkdir()
            shutil.copyfile(ROOT / 'hpc_archive/scripts/host-request.jq', root / 'scripts/host-request.jq')
            (root/'site.yaml').write_text("schema_version: 6")
            (root/'runtime/run-fixture').mkdir()
            (root/'runtime/run-fixture/job-launch.json').write_text('{"tls_dir":"/tls","fcs_port":18200}')
            server.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == serve && "$*" == *"--job-context-env FLEXSERV_JOB_CONTEXT"* ]]
[[ "$*" == *"--pack-dir $FLEXSERV_JOB_DIR/runtime/run-fixture/packs-$SLURM_PROCID"* ]]
[[ "$FLEXSERV_TRUST_REMOTE_CODE" == true ]]
[[ "$ALL_SMI_AMD_PLUGIN" == "$FLEXSERV_HOME/bin/liball_smi_amd.so" ]]
printf '%s' "$FLEXSERV_JOB_CONTEXT" > "$TRACE_HOST"
printf '%s' "${PACK_TO_LOAD-unset}" > "$TRACE_ENV"
''');server.chmod(0o700)
            shell = 'source "$1"; source "$2"; check_platform(){ :; }; check_installed_libraries(){ :; }; realpath(){ echo "$2"; }; fcs_worker "$3" "$3/runtime/run-fixture"'
            env = dict(os.environ, FLEXSERV_SITE_CONFIG_FILE=str(root/'site.yaml'), SLURM_PROCID='0', SLURMD_NODENAME='node-a', FLEXSERV_PREPARE_BACKENDS='1',
                FLEXSERV_HOME=str(root), FLEXSERV_SITE_SNAPSHOT_SHA256='a'*64, FLEXSERV_TRUST_REMOTE_CODE='true',
                FLEXSERV_VLLM_VENV_PHYSICAL=str(root/'venvs/vllm'),
                FLEXSERV_VENV_ROOT=str(root/'venvs'), FLEXSERV_VLLM_VENV_PATH=str(root/'venvs/vllm'),
                PRI_MODEL_REPO=str(root/'private path "quoted"'), PUB_MODEL_REPO=str(root/'public'), MCP_PRINCIPAL='fixture',
                HARDWARE_ENV='fixture', FLEXSERV_ACCELERATOR_BACKEND='cuda', FLEXSERV_GPU_DEVICES='0,1',
                FLEXSERV_SERVICE_PORT_START='18000', FLEXSERV_SERVICE_PORT_END='18100', PACK_TO_LOAD='untrusted.zip',
                FLEXSERV_ADDITIONAL_PACK_IDS="edu.lab.experiment",
                TRACE_HOST=str(root/'host.json'), TRACE_ENV=str(root/'environment'))
            result = subprocess.run(['bash','-euc',shell,'test',str(RUNTIME),str(LAUNCH),str(root)],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            request = json.loads((root/'host.json').read_text())
            self.assertNotIn("trust_remote_code", request)
            self.assertEqual(request["private_repo"], env["PRI_MODEL_REPO"])
            self.assertEqual(request["gpu_devices"], ["0", "1"])
            self.assertNotIn("packs", request)
            self.assertNotIn("output_dir", request)
            self.assertEqual(request['bind'], '127.0.0.1')
            self.assertEqual(request['principal'], 'workflow')
            self.assertNotIn('pack', request)
            self.assertEqual((root/'environment').read_text(), 'unset')
            self.assertEqual((root/"runtime/run-fixture/packs-0").stat().st_mode & 0o777,0o700)
            env["SLURM_PROCID"]="1"
            subprocess.run(["bash","-euc",shell,"test",str(RUNTIME),str(LAUNCH),str(root)],env=env,check=True)
            self.assertTrue((root/"runtime/run-fixture/packs-1").is_dir())

    def test_optional_packs_use_only_named_job_grants_and_private_stores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fcs=self.prepare_fixture(root)
            self.assertEqual(self.call_prepare(root,fcs).returncode,0)
            def configure(ids):
                env=dict(os.environ, FLEXSERV_JOB_DIR=str(root),FLEXSERV_RUNTIME=str(root/"runtime"),
                         FCS_BIN=str(fcs),FLEXSERV_ADDITIONAL_PACK_IDS=ids,GATEWAY_PACK_DIR="/ambient")
                shell = """
                    source "$1"
                    job_tool_grants
                    prepare_job_pack_store >/dev/null
                    printf '%s\n' "${GATEWAY_PACK_DIR:-off}" "${GATEWAY_PACK_WATCH_DIR:-off}" \
                      "${GATEWAY_PACK_FCS:-off}" "${GATEWAY_PACK_PINNED:-off}"
                """
                return subprocess.run(["bash","-euc",shell,"test",str(LAUNCH)],env=env,capture_output=True,text=True)
            disabled=configure("")
            self.assertEqual(disabled.returncode,0,disabled.stderr)
            self.assertEqual(disabled.stdout.splitlines()[1:],["off"]*4)
            for invalid in ("*", "io", "io.example.*", "gateway.admin", "io.flexserv.base.admin",
                            "io.item0", "io.item0.child", "io.example", "lab.a,lab.a", "lab.a,lab.a.b"):
                result=configure(invalid)
                self.assertNotEqual(result.returncode,0,invalid)
            result=configure("edu.lab.experiment,org.lab.tools")
            self.assertEqual(result.returncode,0,result.stderr)
            grants,store,watch,binary,pinned=result.stdout.splitlines()
            self.assertEqual([g for g in json.loads(grants) if g.endswith(".*")],
                             ["edu.lab.experiment.*","org.lab.tools.*"])
            self.assertEqual(binary,str(fcs))
            self.assertEqual(Path(store),root/"runtime/gateway-packs")
            self.assertEqual(Path(watch),root/"runtime/pack-inbox")
            self.assertEqual(Path(watch).stat().st_mode & 0o777,0o700)
            packs=json.loads((root/"runtime/packs.json").read_text())["packs"]
            self.assertEqual(pinned.split(":"),[p["path"] for p in packs])


    def test_wait_marker_detects_timeout_and_rank_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, reason in [('timeout','timed out'),('failed','FCS exited')]:
                shell = """
                    source "$1"
                    FLEXSERV_RUNTIME="$2"
                    STARTUP_TIMEOUT_SECONDS=0
                    GATEWAY_PID=$$
                    if [[ $3 == failed ]]; then SRUN_PID=999999999; fi
                    wait_marker "$2/ready.json"
                """
                result=subprocess.run(['bash','-euc',shell,'test',str(LAUNCH),tmp,mode],
                                      text=True,capture_output=True,timeout=5)
                self.assertNotEqual(result.returncode,0)
                self.assertIn(reason,result.stderr)

    def test_missing_runtime_file_is_actionable_before_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(ROOT/'hpc_archive/scripts',root/'scripts')
            shutil.copyfile(ROOT/'site_release/start-installed.sh', root/'scripts/start-installed.sh')
            result=subprocess.run(['bash','-euc','source "$1"; FLEXSERV_HOME=$2; check_installed_libraries',
                                   'test',str(root/'scripts/start-installed.sh'),tmp],text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Missing installed runtime file',result.stderr)

if __name__ == '__main__':
    unittest.main()
