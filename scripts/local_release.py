#!/usr/bin/env python3
"""Build the FlexServ component releases and the Tapis bundle on this machine.

The same steps the release workflows run, without GitHub Actions and without any repository
token: every input is a local checkout.

  gateway    flexserv-gateway-linux-{amd64,arm64}.tar.gz and build evidence, in a manylinux 2.28
             container per architecture (FlexServ's scripts/build_linux_release.sh)
  workbench  flexserv-workbench.tar.gz, on this machine (workbench/build.sh, assemble.sh, release.py)
  fcs        fcs-linux-{amd64,arm64}.tar.gz, evidence and the native tool contracts, in the same
             containers (FlexServ-FCS's scripts/build_linux_release.sh)
  packs      the official packs, examples and tutorials, signed with --signing-key
             (FlexServ-FCS-Pack's scripts/release_packs.py)
  bundle     Tapis-FlexServ.zip from those four, through this repository's own
             prepare_release_inputs.py and assemble_bundle.py, as the publish workflow does

Each component is built from one commit of its checkout (--ref, default feature/vscode_ui on the
tapis-project remote), never from uncommitted files. Each lands in <output>/<component>/ exactly
as its GitHub release would hold it, with release-assets.sha256.

--publish then tags each commit (gateway-<v>, fcs-<v>, pack-v<v>, tapis-flexserv-<v>), pushes
the tags and publishes the assets as GitHub releases with each repository's own
scripts/publish_component_release.sh. Without --publish nothing leaves this machine.

Needs: git, python3 with PyYAML and cryptography, docker or podman (amd64 runs emulated on an
ARM Mac and is slow), Node.js and pnpm at the versions Code-OSS pins for the workbench (a
.vscode-toolchain/ beside the checkouts is used when present), and gh for --publish.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

DEPLOYER = Path(__file__).resolve().parents[1]
ARCHES = {'amd64': ('linux/amd64', 'x86_64', 'linux-x86_64'),
          'arm64': ('linux/arm64', 'aarch64', 'linux-aarch64')}
REPOSITORIES = {
    'gateway': 'tapis-project/FlexServ',
    'fcs': 'tapis-project/FlexServ-FCS',
    'pack': 'tapis-project/FlexServ-FCS-Pack',
    'site': 'tapis-project/FlexServ-Site-Configs',
    'deployer': 'tapis-project/FlexServ-Deployer',
}
CHECKOUTS = {'gateway': 'FlexServ', 'fcs': 'FlexServ-FCS', 'pack': 'FlexServ-FCS-Pack',
             'site': 'FlexServ-Site-Configs'}
SITE_PIN = {'gateway': 'flexserv/gateway/site-config.commit', 'fcs': 'site-config.commit'}
STAGES = ('gateway', 'workbench', 'fcs', 'packs', 'bundle')
ALL_SMI = 'https://github.com/lablup/all-smi.git'
VSCODE = 'https://github.com/microsoft/vscode.git'
NATIVE_CONTRACTS = 'native-tool-contracts.json'


def tags(version):
    """The release tag of each repository for one version."""
    return {'gateway': f'gateway-{version}', 'fcs': f'fcs-{version}', 'pack': f'pack-v{version}',
            'deployer': f'tapis-flexserv-{version}'}


def say(message):
    print(f'==> {message}', flush=True)


def run(command, cwd=None, env=None, capture=False):
    """Run a command, echoing it; return its stdout when `capture`."""
    print('$ ' + ' '.join(str(part) for part in command), flush=True)
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True,
                            text=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_inventory(directory):
    """Write release-assets.sha256 as publish_component_release.sh does: every regular file but
    the inventory, in C-locale name order. Return {name: digest} including the inventory."""
    directory = Path(directory)
    lines, digests = [], {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name.encode()):
        if path.name == 'release-assets.sha256':
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Release assets must be regular files: {path}')
        digests[path.name] = sha256_file(path)
        lines.append(f'{digests[path.name]}  {path.name}')
    if not lines:
        raise ValueError(f'No release assets in {directory}')
    inventory = directory / 'release-assets.sha256'
    inventory.write_text('\n'.join(lines) + '\n')
    digests[inventory.name] = sha256_file(inventory)
    return digests


def resolved_entry(component, branch, tag, commit, digests):
    """One component of the resolved.json that download_component_releases.py writes."""
    return dict(repository=REPOSITORIES[component], branch=branch, tag=tag, commit=commit,
                release_id=None, assets=digests)


def publisher_key(pem_path):
    """The unpadded base64url raw public key of an Ed25519 PKCS#8 PEM."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = serialization.load_pem_private_key(Path(pem_path).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError('The signing key must be Ed25519')
    raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.urlsafe_b64encode(raw).decode().rstrip('=')


class Release:
    def __init__(self, args):
        self.args = args
        self.version = args.version
        self.tags = tags(args.version)
        self.output = Path(args.output or DEPLOYER / 'local-release' / args.version).resolve()
        self.cache = Path(args.cache).expanduser().resolve()
        self.engine = args.engine
        workspace = Path(args.workspace).resolve()
        self.checkouts = {name: Path(getattr(args, name) or workspace / folder).resolve()
                          for name, folder in CHECKOUTS.items()}
        self.workspace = workspace
        self.commits = {}

    # Sources -------------------------------------------------------------------------------

    def remote(self, component):
        """The remote of a checkout that points at its tapis-project repository."""
        checkout = self.checkouts[component]
        wanted = REPOSITORIES[component].lower()
        for line in run(['git', '-C', checkout, 'remote', '-v'], capture=True).splitlines():
            name, url, *_ = line.split()
            if url.lower().removesuffix('.git').endswith(wanted):
                return name
        raise SystemExit(f'{checkout} has no remote for {REPOSITORIES[component]}')

    def commit(self, component):
        """The commit to release: --ref on the tapis-project remote, else --ref itself."""
        if component not in self.commits:
            checkout, ref = self.checkouts[component], self.args.ref
            remote = self.remote(component)
            if not self.args.offline:
                run(['git', '-C', checkout, 'fetch', '--quiet', remote])
            for candidate in (f'{remote}/{ref}', ref):
                try:
                    sha = run(['git', '-C', checkout, 'rev-parse', '--verify', '--quiet',
                               candidate + '^{commit}'], capture=True)
                except subprocess.CalledProcessError:
                    continue
                self.commits[component] = (sha, candidate)
                say(f'{component}: {candidate} = {sha}')
                break
            else:
                raise SystemExit(f'{checkout}: no commit {ref}')
        return self.commits[component][0]

    def snapshot(self, component, name, commit=None):
        """A clean clone of the checkout at the release commit, reused between runs so that a
        build's target directory survives. Uncommitted files never reach it."""
        commit = commit or self.commit(component)
        directory = self.cache / 'src' / name
        if not (directory / '.git').is_dir():
            directory.parent.mkdir(parents=True, exist_ok=True)
            run(['git', 'clone', '--quiet', '--no-checkout', self.checkouts[component], directory])
        run(['git', '-C', directory, 'fetch', '--quiet', self.checkouts[component], commit])
        run(['git', '-C', directory, 'checkout', '--quiet', '--force', '--detach', commit])
        run(['git', '-C', directory, 'clean', '-ffdxq', '-e', 'target', '-e', '.all-smi-source',
             '-e', 'node_modules'])
        return directory

    def site_config(self, pins):
        """The site configuration checkout at the one commit both components pin."""
        if len(set(pins)) != 1:
            raise SystemExit(f'The Gateway and FCS pin different site configurations: {sorted(set(pins))}')
        pin = pins[0]
        directory = self.snapshot('site', 'site-configs', commit=pin)
        if run(['git', '-C', directory, 'rev-parse', 'HEAD'], capture=True) != pin:
            raise SystemExit('Site configuration checkout is not at its pin')
        return directory, pin

    # Containers ----------------------------------------------------------------------------

    def image(self, component, arch, source):
        """A manylinux 2.28 image with the component's own build dependencies installed once."""
        prepare = (source / 'scripts/prepare_ci_linux.sh').read_bytes()
        tag = f'flexserv-local-build:{component}-{arch}-{hashlib.sha256(prepare).hexdigest()[:12]}'
        if subprocess.run([self.engine, 'image', 'inspect', tag], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0:
            return tag
        platform, machine, _ = ARCHES[arch]
        with tempfile.TemporaryDirectory() as context:
            shutil.copyfile(source / 'scripts/prepare_ci_linux.sh', Path(context) / 'prepare_ci_linux.sh')
            (Path(context) / 'Dockerfile').write_text(f'''FROM quay.io/pypa/manylinux_2_28_{machine}
COPY prepare_ci_linux.sh /tmp/prepare_ci_linux.sh
RUN GITHUB_PATH=/tmp/github_path bash /tmp/prepare_ci_linux.sh {arch} \\
 && git config --global --add safe.directory '*'
ENV PATH=/root/.cargo/bin:$PATH CARGO_HOME=/root/.cargo RUSTUP_HOME=/root/.rustup \\
    LIBCLANG_PATH=/usr/lib64 RUSTFLAGS= RUSTC_WRAPPER=
''')
            say(f'Building the {component} {arch} build image (once)')
            run([self.engine, 'build', '--platform', platform, '-t', tag, context])
        return tag

    def container(self, image, arch, mounts, command, workdir='/src', env=None):
        platform = ARCHES[arch][0]
        line = [self.engine, 'run', '--rm', '--platform', platform, '-w', workdir]
        for source, target, mode in mounts:
            line += ['-v', f'{source}:{target}{":" + mode if mode else ""}']
        for key, value in (env or {}).items():
            line += ['-e', f'{key}={value}']
        if self.args.jobs:
            line += ['-e', f'CARGO_BUILD_JOBS={self.args.jobs}']
        run(line + [image] + command)

    def native(self, component, arch, extra_setup=None):
        """Run the component's build_linux_release.sh for one architecture; return its dist/."""
        source = self.snapshot(component, f'{component}-{arch}')
        if extra_setup:
            extra_setup(source)
        pin = (source / SITE_PIN[component]).read_text().strip()
        site, pin = self.site_config([pin])
        image = self.image(component, arch, source)
        shutil.rmtree(source / 'dist', ignore_errors=True)
        volume = f'flexserv-local-{component}-{arch}'
        say(f'{component} {arch}: build_linux_release.sh (amd64 is emulated on ARM Macs: slow)')
        self.container(image, arch, [
            (source, '/src', ''),
            (f'{volume}-target', '/src/target', ''),
            (f'{volume}-registry', '/root/.cargo/registry', ''),
            (f'{volume}-git', '/root/.cargo/git', ''),
            (f'{volume}-rustup', '/root/.rustup', ''),
            (site, '/site', 'ro'),
        ], ['bash', 'scripts/build_linux_release.sh', arch], env={
            'FLEXSERV_SITE_CONFIG_FILE': '/site/site-config/site_config.yaml',
            'FLEXSERV_SITE_CONFIG_COMMIT': pin,
        })
        return source / 'dist', pin, image

    def collect(self, component, dists, pin):
        """Merge both architectures' dist/ into <output>/<component>/ and check them as the
        publish job does: one pinned site configuration, the same digest on both."""
        target = self.output / component
        target.mkdir(parents=True, exist_ok=True)
        prefix = {'gateway': 'flexserv-gateway', 'fcs': 'fcs'}[component]
        for stale in target.iterdir():
            # The workbench shares the Gateway release; it is replaced by its own stage.
            if not stale.name.startswith('flexserv-workbench'):
                stale.unlink()
        for dist in dists:
            for path in dist.iterdir():
                shutil.copy2(path, target / path.name)
        commits, digests = set(), set()
        for arch in self.arches:
            platform = ARCHES[arch][2]
            commits.add((target / f'{prefix}-{platform}-site-config-commit.txt').read_text().strip())
            digests.add((target / f'{prefix}-{platform}-site-config-sha256.txt').read_text().strip())
        if commits != {pin} or len(digests) != 1:
            raise SystemExit(f'{component}: architectures built against different site configurations')
        return target

    # Stages --------------------------------------------------------------------------------

    def stage_gateway(self):
        dists, pin = [], None
        for arch in self.arches:
            dist, pin, _ = self.native('gateway', arch)
            dists.append(dist)
        self.collect('gateway', dists, pin)

    def stage_workbench(self):
        source = self.snapshot('gateway', 'gateway-host')
        env = self.node_env()
        vscode_web = Path(self.args.vscode_web).resolve() if self.args.vscode_web else self.vscode_web(source, env)
        say('workbench: the FlexServ application (newui)')
        run(['npm', 'ci'], cwd=source / 'newui', env=env)
        run(['npm', 'run', 'build'], cwd=source / 'newui', env=env)
        served = self.cache / 'workbench-served'
        run(['bash', source / 'workbench/assemble.sh', vscode_web, served], cwd=source, env=env)
        target = self.output / 'gateway'
        target.mkdir(parents=True, exist_ok=True)
        run([sys.executable, source / 'workbench/release.py', 'package', served, target], cwd=source)

    def node_env(self):
        """PATH with the pinned Node.js and pnpm of .vscode-toolchain/ when it exists."""
        env = dict(os.environ)
        toolchain = Path(self.args.toolchain or self.workspace / '.vscode-toolchain')
        extra = sorted(toolchain.glob('node-v*/bin')) + [toolchain / 'pnpm/node_modules/.bin']
        extra = [str(path) for path in extra if path.is_dir()]
        if extra:
            env['PATH'] = os.pathsep.join(extra + [env['PATH']])
        return env

    def vscode_web(self, source, env):
        """The Code-OSS web build at the pinned tag with FlexServ's patches, rebuilt only when the
        tag, build.sh, fork.py, removed-features.txt or a patch changes."""
        workbench = source / 'workbench'
        tag = (workbench / 'vscode.tag').read_text().strip()
        inputs = [workbench / 'build.sh', workbench / 'fork.py', workbench / 'removed-features.txt',
                  *sorted((workbench / 'patches').glob('*.patch'))]
        stamp = hashlib.sha256(tag.encode() + b''.join(p.read_bytes() for p in inputs)).hexdigest()
        checkout, build = self.cache / 'vscode', self.cache / 'vscode-web'
        stamp_file = self.cache / 'vscode-web.stamp'
        if build.is_dir() and stamp_file.is_file() and stamp_file.read_text().strip() == stamp:
            say(f'workbench: reusing the Code-OSS {tag} web build')
            return build
        if not (checkout / '.git').is_dir() or run(
                ['git', '-C', checkout, 'describe', '--tags', '--exact-match'], capture=True) != tag:
            shutil.rmtree(checkout, ignore_errors=True)
            run(['git', 'clone', '--quiet', '--depth', '1', '--branch', tag, VSCODE, checkout])
        say(f'workbench: building the Code-OSS {tag} web fork (long; cached afterwards)')
        stamp_file.unlink(missing_ok=True)
        run(['bash', workbench / 'build.sh', checkout], cwd=source, env=env)
        stamp_file.write_text(stamp + '\n')
        return build

    def stage_fcs(self):
        def all_smi(source):
            script = (source / 'scripts/build_linux_release.sh').read_text()
            pin = re.search(r'all-smi: ([0-9a-f]{40})', script)[1]
            checkout = source / '.all-smi-source'
            mirror = self.cache / 'all-smi.git'
            if not mirror.is_dir():
                run(['git', 'clone', '--quiet', '--bare', ALL_SMI, mirror])
            if not (checkout / '.git').exists():
                run(['git', 'clone', '--quiet', '--no-checkout', mirror, checkout])
            try:
                run(['git', '-C', checkout, 'checkout', '--quiet', '--force', '--detach', pin])
            except subprocess.CalledProcessError:
                run(['git', '-C', mirror, 'fetch', '--quiet', ALL_SMI, pin])
                run(['git', '-C', checkout, 'fetch', '--quiet', 'origin', pin])
                run(['git', '-C', checkout, 'checkout', '--quiet', '--force', '--detach', pin])

        dists, pin, image = [], None, None
        for arch in self.arches:
            dist, pin, image = self.native('fcs', arch, all_smi)
            dists.append(dist)
        target = self.collect('fcs', dists, pin)
        self.native_contracts(target, image)

    def native_contracts(self, target, image):
        """native-tool-contracts.json and native-contract-compatibility.json, as the FCS publish
        job writes them: both architectures must export the same schemas, and the schemas must be
        compatible with the preceding published release that carried them."""
        source = self.cache / 'src' / f'fcs-{self.check_arch}'
        sys.path.insert(0, str(source / 'scripts'))
        import compare_native_release_contracts as compare
        inventories = [compare.contract_inventory(target / f'fcs-{ARCHES[a][2]}-smoke.json') for a in self.arches]
        if any(inventory != inventories[0] for inventory in inventories):
            raise SystemExit('FCS architectures export different native tool schemas')
        serialized = json.dumps(inventories[0], indent=2, sort_keys=True) + '\n'
        prior = None
        if not self.args.offline:
            pages = json.loads(run(['gh', 'api', '--paginate', '--slurp',
                                    f'repos/{REPOSITORIES["fcs"]}/releases?per_page=100'], capture=True))
            prior = compare.preceding_release((r for page in pages for r in page), self.tags['fcs'])
        work = self.cache / 'contracts'
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        (work / 'new.json').write_text(serialized)
        if prior:
            asset = next(a for a in prior['assets'] if a['name'] == NATIVE_CONTRACTS)
            data = subprocess.run(['gh', 'api', '-H', 'Accept: application/octet-stream',
                                   f'repos/{REPOSITORIES["fcs"]}/releases/assets/{int(asset["id"])}'],
                                  check=True, stdout=subprocess.PIPE).stdout
            if asset.get('digest') != 'sha256:' + hashlib.sha256(data).hexdigest():
                raise SystemExit(f'{prior["tag_name"]}: {NATIVE_CONTRACTS} differs from its published digest')
            (work / 'previous.json').write_bytes(data)
        else:
            (work / 'previous.json').write_text('[]\n')
        arch = self.check_arch
        package = f'fcs-linux-{arch}'
        shutil.unpack_archive(target / f'{package}.tar.gz', work)
        self.container(image, arch, [(work, '/work', '')],
                       [f'/work/{package}/fcs', 'schema', 'diff', '/work/previous.json', '/work/new.json'])
        (target / NATIVE_CONTRACTS).write_text(serialized)
        report = {'previous_release': prior['tag_name'] if prior else None, 'tool_count': len(inventories[0])}
        (target / 'native-contract-compatibility.json').write_text(json.dumps(report, indent=2) + '\n')
        shutil.rmtree(work)

    def stage_packs(self):
        source = self.snapshot('pack', 'pack-host')
        run([sys.executable, 'scripts/check_release_version.py', self.version], cwd=source)
        target, partial = self.output / 'pack', self.output / 'pack.partial'
        shutil.rmtree(partial, ignore_errors=True)
        command = [sys.executable, 'scripts/release_packs.py', '--output', partial]
        if self.args.signing_key:
            key = Path(self.args.signing_key).expanduser().resolve()
            command += ['--signing-key', key, '--scan-reports', 'scan-reports']
        else:
            say('packs: UNSIGNED (--unsigned); FCS refuses unsigned packs in a real job')
        run(command, cwd=source)
        if self.args.signing_key:
            run([sys.executable, 'scripts/check_release_version.py', '--signatures', partial,
                 '--publisher-key', publisher_key(key)], cwd=source)
        # Replace the previous pack release only once this one is complete.
        shutil.rmtree(target, ignore_errors=True)
        partial.rename(target)

    def stage_bundle(self):
        """Feed the four local releases to prepare_release_inputs.py and assemble_bundle.py
        exactly as the publish workflow feeds the downloaded ones."""
        bundle = self.output / 'bundle'
        shutil.rmtree(bundle, ignore_errors=True)
        downloaded = bundle / 'downloaded'
        resolved = {}
        for component in ('gateway', 'fcs', 'pack'):
            source = self.output / component
            if not source.is_dir():
                raise SystemExit(f'Build the {component} release first ({source} is missing)')
            shutil.copytree(source, downloaded / component)
            digests = write_inventory(downloaded / component)
            resolved[component] = resolved_entry(component, self.args.ref, self.tags[component],
                                                 self.commit(component), digests)
        (downloaded / 'resolved.json').write_text(json.dumps(resolved, indent=2) + '\n')
        dist = bundle / 'dist'
        run([sys.executable, 'scripts/prepare_release_inputs.py', '--downloads', downloaded, '--output', dist],
            cwd=DEPLOYER)
        packs = sorted(json.loads((dist / 'revisions.json').read_text())['pack']['packs'])
        arch = self.check_arch
        image = self.image('fcs', arch, self.snapshot('fcs', f'fcs-{arch}'))
        fcs = f'/bundle/dist/binaries/fcs-{arch}.bin'
        lint = ' && '.join(
            [f'{fcs} pack lint --allow-unsigned /bundle/downloaded/pack/{name} > /bundle/dist/{name}-check.json'
             for name in packs]
            + [f'{fcs} pack lint --allow-unsigned '
               + ' '.join(f'/bundle/downloaded/pack/{name}' for name in packs)
               + ' > /bundle/dist/combined-pack-check.json'])
        say('bundle: every pack alone and all together in the released FCS')
        self.container(image, arch, [(bundle, '/bundle', '')], ['bash', '-c', f'chmod u+x {fcs} && {lint}'])
        zip_path = dist / 'Tapis-FlexServ.zip'
        run([sys.executable, 'scripts/assemble_bundle.py', '--source', 'hpc_archive', '--binaries',
             dist / 'binaries', '--workbench', dist / 'workbench/flexserv-workbench.tar.gz', '--pack-tag',
             self.tags['pack'], '--revisions', dist / 'revisions.json', '--output', zip_path], cwd=DEPLOYER)
        run(['unzip', '-tq', zip_path])
        target = self.output / 'deployer'
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir()
        for path in dist.iterdir():
            if path.name.startswith('Tapis-FlexServ.zip') or path.name.endswith('-check.json'):
                shutil.copy2(path, target / path.name)
        shutil.copy2(dist / 'revisions.json', target / 'revisions.json')
        say(f'bundle: {target / "Tapis-FlexServ.zip"}')

    # Publication ---------------------------------------------------------------------------

    def publish(self):
        """Tag each commit, push the tag and publish the local assets as the release."""
        deployer = run(['git', '-C', DEPLOYER, 'rev-parse', 'HEAD'], capture=True)
        if run(['git', '-C', DEPLOYER, 'status', '--porcelain', '--untracked-files=no'], capture=True):
            raise SystemExit('Commit the Deployer changes before publishing the bundle')
        # Each repository's own publication helper; the Deployer has none and uses the Pack's,
        # which reads the repository and commit from the environment like the others.
        scripts = {c: self.snapshot(c, f'{c}-host') for c in ('fcs', 'pack', 'gateway')}
        scripts['deployer'] = scripts['pack']
        plan = [(c, self.commit(c), self.checkouts[c], scripts[c], self.output / c)
                for c in ('fcs', 'pack', 'gateway')]
        plan.append(('deployer', deployer, DEPLOYER, scripts['deployer'], self.output / 'deployer'))
        for component, commit, checkout, scripts, assets in plan:
            if not assets.is_dir():
                raise SystemExit(f'Nothing to publish for {component}: {assets} is missing')
            branch_head = run(['gh', 'api', f'repos/{REPOSITORIES[component]}/commits/{self.args.ref}',
                               '--jq', '.sha'], capture=True)
            status = run(['gh', 'api', f'repos/{REPOSITORIES[component]}/compare/{commit}...{branch_head}',
                          '--jq', '.status'], capture=True)
            if status not in ('ahead', 'identical'):
                raise SystemExit(f'{component}: {commit} is not on {REPOSITORIES[component]} {self.args.ref}')
        for component, commit, checkout, scripts, assets in plan:
            tag = self.tags[component]
            say(f'publish {REPOSITORIES[component]} {tag} at {commit}')
            remote = self.remote(component) if component != 'deployer' else 'origin'
            existing = subprocess.run(['git', '-C', checkout, 'ls-remote', '--tags', remote, f'refs/tags/{tag}'],
                                      check=True, text=True, stdout=subprocess.PIPE).stdout.split()
            if existing and existing[0] != commit:
                raise SystemExit(f'{tag} already exists at {existing[0]}, not {commit}')
            if not existing:
                run(['git', '-C', checkout, 'push', remote, f'{commit}:refs/tags/{tag}'])
            publisher = scripts / 'scripts/publish_component_release.sh'
            staged = self.cache / 'publish' / component
            shutil.rmtree(staged, ignore_errors=True)
            shutil.copytree(assets, staged)
            (staged / 'release-assets.sha256').unlink(missing_ok=True)
            env = dict(os.environ, GITHUB_REPOSITORY=REPOSITORIES[component], GITHUB_SHA=commit)
            run(['bash', publisher, tag, staged], cwd=scripts, env=env)

    # Driver --------------------------------------------------------------------------------

    def main(self):
        self.arches = self.args.arch
        # Checks that run a built FCS use the architecture this machine runs natively.
        native = 'arm64' if os.uname().machine in ('arm64', 'aarch64') else 'amd64'
        self.check_arch = native if native in self.arches else self.arches[0]
        stages = self.args.stages
        self.output.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        say(f'FlexServ {self.version}: {", ".join(stages)} -> {self.output}')
        for stage in STAGES:
            if stage in stages:
                say(f'stage {stage}')
                getattr(self, 'stage_' + stage)()
        for component in ('gateway', 'fcs', 'pack', 'deployer'):
            directory = self.output / component
            if directory.is_dir() and component != 'deployer':
                write_inventory(directory)
        commits = {c: v[0] for c, v in self.commits.items()}
        (self.output / 'local-release.json').write_text(json.dumps(
            dict(version=self.version, ref=self.args.ref, tags=self.tags, commits=commits), indent=2) + '\n')
        if self.args.publish:
            self.publish()
        say(f'done: {self.output}')


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', required=True, help='release version, e.g. 2.0.0')
    key = parser.add_mutually_exclusive_group(required=True)
    key.add_argument('--signing-key', help="the publisher's Ed25519 PKCS#8 PEM for the packs")
    key.add_argument('--unsigned', action='store_true', help='package the packs unsigned (development only)')
    parser.add_argument('--ref', default='feature/vscode_ui', help='branch or commit of every repository')
    parser.add_argument('--stages', default=','.join(STAGES), help='comma-separated subset of ' + ','.join(STAGES))
    parser.add_argument('--arch', default='amd64,arm64', help='comma-separated subset of amd64,arm64')
    parser.add_argument('--engine', default=os.environ.get('CONTAINER_ENGINE', 'docker'), help='docker or podman')
    parser.add_argument('--jobs', type=int, help='CARGO_BUILD_JOBS inside the containers')
    parser.add_argument('--workspace', default=str(DEPLOYER.parent), help='folder holding the checkouts')
    for name, folder in CHECKOUTS.items():
        parser.add_argument('--' + {'gateway': 'flexserv', 'fcs': 'fcs', 'pack': 'pack', 'site': 'site-configs'}[name],
                            dest=name, help=f'checkout of {REPOSITORIES[name]} (default <workspace>/{folder})')
    parser.add_argument('--output', help='default <deployer>/local-release/<version>')
    parser.add_argument('--cache', default='~/.cache/flexserv-local-release', help='clones, Code-OSS build')
    parser.add_argument('--vscode-web', help='use this Code-OSS web build instead of building one')
    parser.add_argument('--toolchain', help='folder with node-v*/ and pnpm/ (default <workspace>/.vscode-toolchain)')
    parser.add_argument('--offline', action='store_true', help='no git fetch and no GitHub lookups')
    parser.add_argument('--publish', action='store_true', help='push tags and publish the GitHub releases')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?', args.version):
        parser.error('--version must look like 2.0.0 or 2.0.0-rc.1')
    args.stages = [s for s in args.stages.split(',') if s]
    args.arch = [a for a in args.arch.split(',') if a]
    if not set(args.stages) <= set(STAGES) or not args.stages:
        parser.error('--stages takes ' + ','.join(STAGES))
    if not set(args.arch) <= set(ARCHES) or not args.arch:
        parser.error('--arch takes amd64,arm64')
    if args.publish and (args.unsigned or set(args.arch) != set(ARCHES)):
        parser.error('--publish needs signed packs and both architectures')
    if args.publish and args.offline:
        parser.error('--publish cannot be offline')
    return args


if __name__ == '__main__':
    try:
        Release(parse()).main()
    except subprocess.CalledProcessError as error:
        sys.exit(f'Failed ({error.returncode}): {" ".join(map(str, error.cmd))}')
