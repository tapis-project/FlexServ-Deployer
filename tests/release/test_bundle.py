"""Public ZIP layout and simple shell contracts; no site changes or package installs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]


class Bundle(unittest.TestCase):
    def test_deployer_keeps_the_existing_alpha_tag(self):
        workflow=(ROOT/'.github/workflows/publish-flexserv-bundle.yml').read_text()
        publisher=(ROOT/'scripts/update-alpha-channel.sh').read_text()
        self.assertNotIn('gh release create', workflow+publisher)
        self.assertNotIn('git tag', workflow+publisher)
        self.assertNotIn('alpha-45', workflow+publisher)
        self.assertIn('retention-days: 90', workflow)
        self.assertNotIn('update-alpha-channel.sh', workflow)
        self.assertIn('inputs.publish_release', workflow)
        self.assertIn('refs/heads/feature/1.5.0-alpha', publisher)

    def test_bash_syntax_and_help(self):
        for path in (ROOT/'hpc_archive').rglob('*.sh'):
            subprocess.run(['bash','-n',str(path)],check=True)
        output=subprocess.check_output(['bash',str(ROOT/'hpc_archive/app/run_flexserv.sh'),'--help'],text=True)
        self.assertIn('--control-plane-only',output)

    def test_site_paths_and_no_source_side_effects(self):
        for path in (ROOT/'hpc_archive/scripts').glob('*.sh'):
            result=subprocess.run(['bash','-c','set -euo pipefail; source "$1"','test',str(path)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout,'')

    def test_owned_tls_cleanup_preserves_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); run='run-'+'a'*32
            (root/'config/tls'/run).mkdir(parents=True); (root/'config/tls'/run/'key').write_text('fixture')
            (root/'runtime').mkdir(); (root/'runtime/status').write_text('retained')
            command='source "$1"; FLEXSERV_JOB_DIR="$2"; FLEXSERV_USER_ROOT="$2"; FLEXSERV_RUN_ID="$3"; TUNNEL_PIDS=(); concrete_cleanup_site_resources(){ :; }; cleanup_flexserv'
            subprocess.run(['/bin/bash','-euc',command,'test',str(ROOT/'hpc_archive/scripts/launch-flexserv.sh'),str(root),run],check=True)
            self.assertFalse((root/'config/tls'/run).exists());self.assertEqual((root/'runtime/status').read_text(),'retained')

    def test_plaintext_tunnel_can_bind_publicly_when_http_selected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'logs').mkdir();(root/'bin').mkdir()
            ssh=root/'bin/ssh';ssh.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$TRACE"\nexec sleep 30\n');ssh.chmod(0o700)
            command='source "$1"; PROTOCOL=http; FLEXSERV_JOB_DIR="$2"; LOGIN_PORT=55000; LOCAL_PORT=8000; FLEXSERV_LOGIN_NODES=fixture; FLEXSERV_LOGIN_PUBLIC_HOSTS=login.example; TUNNEL_PIDS=(); trap \'kill "${TUNNEL_PIDS[@]}" 2>/dev/null || true; wait\' EXIT; concrete_setup_reverse_tunnels; concrete_setup_access_url; echo "$FLEXSERV_ACCESS_URL"'
            result=subprocess.run(['/bin/bash','-ec',command,'test',str(ROOT/'hpc_archive/scripts/site/tacc.sh'),str(root)],
                env=dict(os.environ,PATH=str(root/'bin')+':'+os.environ['PATH'],TRACE=str(root/'trace')),capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('-R 0.0.0.0:55000:127.0.0.1:8000',(root/'trace').read_text())
            self.assertIn('http://login.example:55000',result.stdout)

    def test_shell_files_never_embed_or_dispatch_python_glue(self):
        for path in [*(ROOT/'hpc_archive').rglob('*.sh'),*(ROOT/'interactive-slurm').rglob('*.sh'),*(ROOT/'tapis_def').rglob('*.sh')]:
            text=path.read_text()
            self.assertNotRegex(text,r'\bpython[0-9.]*\s+(?:-c|-\s|[^\s]+\.py\b)',str(path))
            self.assertNotRegex(text,r'(?m)^\s*(?:import|from)\s+\w+',str(path))
        help=subprocess.check_output(['bash',str(ROOT/'hpc_archive/app/run_flexserv.sh'),'--help'],text=True)
        self.assertIn('--enable-https',help);self.assertNotIn('--trust-remote-code',help)
        self.assertIn('HTTPS is the default',help)

    def test_missing_tap_falls_back_to_random_token_and_own_login_port(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'bin').mkdir()
            ssh=root/'bin/ssh';ssh.write_text('#!/usr/bin/env bash\nif [[ "$1" == -G ]]; then echo "hostname login.example"; else echo "LISTEN 0 128 0.0.0.0:22000 0.0.0.0:*"; fi\n');ssh.chmod(0o700)
            command='source "$1"; source "$2"; TAP_FUNCTIONS="$3/missing"; ENABLE_HTTPS=0; unset RAND_TOKEN LOGIN_PORT; concrete_setup_environment; concrete_setup_random_token; concrete_setup_login_port; TLS_CERT=stale; TLS_KEY=stale; concrete_setup_cert_tls; [[ -z ${TLS_CERT+x} && -z ${TLS_KEY+x} ]]; printf "%s %s %s\\n" "$TAP_AVAILABLE" "$RAND_TOKEN" "$LOGIN_PORT"'
            result=subprocess.run(['/bin/bash','-ec',command,'test',str(ROOT/'hpc_archive/scripts/common.sh'),str(ROOT/'hpc_archive/scripts/site/tacc.sh'),str(root)],
                env=dict(os.environ,PATH=str(root/'bin')+':'+os.environ['PATH'],FLEXSERV_LOGIN_NODES='fixture'),capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            available,token,port=result.stdout.split()
            self.assertEqual(available,'0');self.assertRegex(token,r'^[a-f0-9]{64}$')
            self.assertTrue(20000<=int(port)<60000);self.assertNotEqual(port,'22000')

    def test_https_requires_tap_certificate_and_never_silently_uses_http(self):
        command='source "$1"; ENABLE_HTTPS=1; TAP_AVAILABLE=0; SLURM_JOB_ID=fixture; setup_public_tls'
        result=subprocess.run(['/bin/bash','-ec',command,'test',str(ROOT/'hpc_archive/scripts/common.sh')],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('TAP certificate/key',result.stderr)

    def test_tacc_app_and_job_generator_use_current_native_contract(self):
        app=json.loads((ROOT/'tapis_def/1.5.0/app.json').read_text())
        self.assertEqual((app['id'],app['version']),('FlexServ-1.5.0','1.5.0'))
        self.assertEqual((app['runtime'],app['jobType']),('ZIP','BATCH'))
        self.assertEqual(app['containerImage'],'https://github.com/tapis-project/FlexServ-Deployer/releases/download/tapis-flexserv-1.5.0-alpha-44/Tapis-FlexServ.zip')
        self.assertNotIn('runtimeOptions',app);self.assertNotIn('name',app)
        parameters=app['jobAttributes']['parameterSet']
        variables={v['key']:v['value'] for v in parameters['envVariables']}
        self.assertEqual(variables['FLEXSERV_RUNTIME_ROOT'],'HOST_EVAL($SCRATCH)/flexserv')
        self.assertEqual(variables['PACK_TO_LOAD'],'tapis-pack.zip;vllm-pack.zip')
        self.assertTrue({'FLEXSERV_SITE_CONFIG_FILE','FLEXSERV_SYSTEM_ID','FLEXSERV_SITE_ID','FLEXSERV_FCS_SITE_DIR'} <= variables.keys())
        self.assertEqual({v['arg'] for v in parameters['appArgs']},{'--enable-https','--trust-remote-code','--control-plane-only'})
        result=subprocess.check_output(['bash',str(ROOT/'tapis_def/1.5.0/prepare-job.sh')],
            env=dict(os.environ,FLEXSERV_SITE_CONFIG_FILE='/cluster/config path.yaml',TAPIS_EXEC_SYSTEM_ID='fixture-system',TAPIS_LOGICAL_QUEUE='fixture',TAPIS_ALLOCATION='fixture123',FLEXSERV_RUNTIME_ROOT='/scratch/fixture state',PACK_TO_LOAD='./custom one.zip;vllm-pack.zip'),text=True)
        job=json.loads(result);self.assertEqual(job['appId'],app['id']);self.assertEqual(job['appVersion'],app['version'])
        self.assertEqual({v['key']:v['value'] for v in job['parameterSet']['envVariables']}['FLEXSERV_SITE_CONFIG_FILE'],'/cluster/config path.yaml')
        flags={arg['name']:arg['include'] for arg in job['parameterSet']['appArgs']}
        self.assertEqual(flags,dict(enableHttps=False,trustRemoteCode=False,controlPlaneOnly=True))
        self.assertEqual(job['parameterSet']['schedulerOptions'][0]['arg'],'-A fixture123')
        self.assertEqual({v['key']:v['value'] for v in job['parameterSet']['envVariables']}['FLEXSERV_RUNTIME_ROOT'],'/scratch/fixture state')
        self.assertEqual({v['key']:v['value'] for v in job['parameterSet']['envVariables']}['PACK_TO_LOAD'],'./custom one.zip;vllm-pack.zip')

    def test_no_allocation_is_rejected(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('SLURM_JOB_NODELIST',None)
        result=subprocess.run(['bash',str(ROOT/'hpc_archive/app/run_flexserv.sh'),'--control-plane-only'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('Slurm allocation',result.stderr)


if __name__=='__main__':unittest.main()
