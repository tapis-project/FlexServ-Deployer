"""Exercise v2 Pack checks and binary provenance without native builds."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('inputs', ROOT / 'scripts/prepare_release_inputs.py')
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)
SITE = 'c' * 40


def write_pack(path, namespace='io/flexserv/backend/vllm'):
    """A v2 pack archive: one namespace inventory, under extension/fcs/ in a .vsix."""
    prefix = 'extension/fcs/' if path.suffix == '.vsix' else ''
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(f'{prefix}{namespace}/pack.yaml', 'apiVersion: fcs.flexserv.tacc/v1\n')
        archive.writestr(f'{prefix}{namespace}/tools/serve/tool.yaml', 'kind: Tool\n')
        if path.suffix == '.vsix':
            archive.writestr('extension.vsixmanifest', '<PackageManifest/>')
            archive.writestr('[Content_Types].xml', '<Types/>')


def write_package(path, package, members, link=False):
    with tarfile.open(path, 'w:gz') as archive:
        directory = tarfile.TarInfo(package); directory.type = tarfile.DIRTYPE; archive.addfile(directory)
        for name, data in members.items():
            info = tarfile.TarInfo(f'{package}/{name}'); info.size = len(data); archive.addfile(info, io.BytesIO(data))
        if link:
            info = tarfile.TarInfo(f'{package}/escape'); info.type = tarfile.SYMTYPE; info.linkname = '/etc/passwd'
            archive.addfile(info)


def downloads(root, case='valid'):
    """Releases as download_component_releases.py leaves them, varied by `case`."""
    source = root / 'downloads'; source.mkdir()
    metadata = {name: dict(commit='a' * 40, repository='tapis-project/' + name) for name in ('gateway', 'fcs', 'pack')}
    (source / 'resolved.json').write_text(json.dumps(metadata))
    for component, prefix, executable, libraries in inputs.COMPONENTS:
        target = source / component; target.mkdir()
        for arch, platform in inputs.ARCHES:
            stem = target / (prefix + '-' + platform)
            commit = 'b' * 40 if case == 'source' else 'a' * 40
            Path(f'{stem}-source.txt').write_text(commit)
            Path(f'{stem}-version.txt').write_text('2' if case == 'version' and arch == 'arm64' else '1')
            Path(f'{stem}-rust.txt').write_text('rustc fixture')
            Path(f'{stem}-site-config-commit.txt').write_text('d' * 40 if case == 'site' and component == 'fcs' else SITE)
            Path(f'{stem}-abi.json').write_text(json.dumps({'architecture': 'wrong' if case == 'abi' else arch}))
            build = f'version: 1\nsource: {"e" * 40 if case == "package_source" else "a" * 40}\nsite-config: {SITE}\n'
            members = {executable: f'{prefix}-{arch}'.encode(), 'BUILD.txt': build.encode()}
            members.update({library: f'{library}-{arch}'.encode() for library in libraries})
            write_package(target / f'{prefix}-linux-{arch}.tar.gz', f'{prefix}-linux-{arch}', members, case == 'link')
    if case != 'workbench':
        (source / 'gateway' / inputs.WORKBENCH).write_bytes(b'workbench-fixture')
    pack = source / 'pack'; pack.mkdir()
    names = ['vllm-pack.zip', 'model-pack.vsix']
    for name in names:
        write_pack(pack / name)
    if case == 'unlisted':
        write_pack(pack / 'extra-pack.zip')
    if case == 'old_pack':
        with zipfile.ZipFile(pack / 'vllm-pack.zip', 'w') as archive:
            archive.writestr('manifest.json', '{}'); archive.writestr('checksums.sha256', '')
    listed = {name: dict(id='io.flexserv.' + name.split('-')[0], version='1.0.0', publisher='flexserv') for name in names}
    (pack / 'pack-source.json').write_text(json.dumps(dict(repository=metadata['pack']['repository'],
        commit='b' * 40 if case == 'pack_source' else 'a' * 40, packs=listed)))
    return source


class ComponentInputs(unittest.TestCase):
    def test_unsafe_pack_members_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vllm-pack.zip'
            for member in ('../outside', 'a//b', '/absolute'):
                with self.subTest(member=member):
                    write_pack(path)
                    with zipfile.ZipFile(path, 'a') as archive:
                        archive.writestr(member, b'not-allowed')
                    with self.assertRaises(ValueError):
                        inputs.read_pack(path)

    def test_pack_needs_exactly_one_inventory_in_the_right_place(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_pack(root / 'model-pack.vsix')
            self.assertEqual(inputs.read_pack(root / 'model-pack.vsix'), 'extension/fcs/io/flexserv/backend/vllm/pack.yaml')
            with zipfile.ZipFile(root / 'loose-pack.vsix', 'w') as archive:
                archive.writestr('io/flexserv/x/pack.yaml', '')
            with zipfile.ZipFile(root / 'two-pack.zip', 'w') as archive:
                archive.writestr('io/a/pack.yaml', ''); archive.writestr('io/b/pack.yaml', '')
            for name in ('loose-pack.vsix', 'two-pack.zip'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    inputs.read_pack(root / name)

    def test_runtime_site_configuration_requires_consistent_sidecar_absence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = downloads(root, 'valid')
            pins = list(source.glob('*/*-site-config-commit.txt'))
            pins.pop().unlink()
            with self.assertRaisesRegex(ValueError, 'different site configurations'):
                inputs.prepare(source, root / 'mixed', 'f' * 40)
            for pin in pins:
                pin.unlink()
            inputs.prepare(source, root / 'dist', 'f' * 40)
            result = json.loads((root / 'dist/revisions.json').read_text())
            for name in ('gateway', 'fcs'):
                self.assertNotIn('site_config_commit', result[name])

    def test_release_provenance_and_cross_architecture_identity(self):
        for case in ('valid', 'source', 'package_source', 'version', 'abi', 'site', 'link', 'workbench',
                     'pack_source', 'unlisted', 'old_pack'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); source = downloads(root, case)
                if case == 'valid':
                    inputs.prepare(source, root / 'dist', 'f' * 40)
                    result = json.loads((root / 'dist/revisions.json').read_text())
                    self.assertEqual(result['gateway']['version'], '1')
                    self.assertEqual(result['fcs']['site_config_commit'], SITE)
                    self.assertEqual(result['gateway']['workbench_sha256'], hashlib.sha256(b'workbench-fixture').hexdigest())
                    self.assertEqual(set(result['pack']['packs']), {'vllm-pack.zip', 'model-pack.vsix'})
                    self.assertEqual((root / 'dist/binaries/fcs-arm64.bin').read_bytes(), b'fcs-arm64')
                    self.assertEqual((root / 'dist/binaries/liball_smi_amd-amd64.so').read_bytes(), b'liball_smi_amd.so-amd64')
                    self.assertEqual(sorted(p.name for p in (root / 'dist/binaries').iterdir()), sorted([
                        'fcs-amd64.bin', 'fcs-arm64.bin', 'flexserv-gateway-amd64.bin', 'flexserv-gateway-arm64.bin',
                        'liball_smi_amd-amd64.so', 'liball_smi_amd-arm64.so']))
                    self.assertTrue((root / 'dist/workbench' / inputs.WORKBENCH).is_file())
                else:
                    with self.assertRaises(ValueError):
                        inputs.prepare(source, root / 'dist', 'f' * 40)


if __name__ == '__main__':
    unittest.main()
