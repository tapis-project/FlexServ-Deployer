"""The local release script's own logic: tags, inventories, options, the bundle's resolved.json."""
import base64
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('local_release', ROOT / 'scripts/local_release.py')
local_release = importlib.util.module_from_spec(spec)
sys.modules['local_release'] = local_release
spec.loader.exec_module(local_release)


class Tags(unittest.TestCase):
    def test_each_repository_has_its_tag(self):
        self.assertEqual(local_release.tags('2.0.0'), {
            'gateway': 'gateway-2.0.0', 'fcs': 'fcs-2.0.0', 'pack': 'pack-v2.0.0',
            'deployer': 'tapis-flexserv-2.0.0'})


class Inventory(unittest.TestCase):
    def test_matches_publish_component_release(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'b.zip').write_bytes(b'b')
            (folder / 'A.txt').write_bytes(b'a')
            (folder / 'release-assets.sha256').write_text('stale\n')
            digests = local_release.write_inventory(folder)
            lines = (folder / 'release-assets.sha256').read_text().splitlines()
            # C-locale order puts upper case first; the inventory never lists itself.
            self.assertEqual(lines, [f'{hashlib.sha256(b"a").hexdigest()}  A.txt',
                                     f'{hashlib.sha256(b"b").hexdigest()}  b.zip'])
            self.assertEqual(set(digests), {'A.txt', 'b.zip', 'release-assets.sha256'})

    def test_refuses_an_empty_release_and_links(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                local_release.write_inventory(directory)
            (Path(directory) / 'link').symlink_to('/etc/hosts')
            with self.assertRaises(ValueError):
                local_release.write_inventory(directory)


class Options(unittest.TestCase):
    def test_a_key_or_unsigned_is_required(self):
        with self.assertRaises(SystemExit):
            local_release.parse(['--version', '2.0.0'])
        args = local_release.parse(['--version', '2.0.0', '--unsigned', '--stages', 'packs,bundle'])
        self.assertEqual(args.stages, ['packs', 'bundle'])
        self.assertEqual(args.arch, ['amd64', 'arm64'])

    def test_publish_needs_a_full_signed_release(self):
        for extra in (['--unsigned'], ['--signing-key', 'k.pem', '--arch', 'arm64'],
                      ['--signing-key', 'k.pem', '--offline']):
            with self.assertRaises(SystemExit):
                local_release.parse(['--version', '2.0.0', '--publish', *extra])

    def test_rejects_unknown_stages_architectures_and_versions(self):
        for extra in (['--stages', 'docs'], ['--arch', 'riscv64']):
            with self.assertRaises(SystemExit):
                local_release.parse(['--version', '2.0.0', '--unsigned', *extra])
        with self.assertRaises(SystemExit):
            local_release.parse(['--version', 'v2', '--unsigned'])


class Bundle(unittest.TestCase):
    def test_resolved_entry_has_what_prepare_release_inputs_reads(self):
        entry = local_release.resolved_entry('pack', 'feature/vscode_ui', 'pack-v2.0.0', 'a' * 40, {'x': 'y'})
        self.assertEqual(entry['repository'], 'tapis-project/FlexServ-FCS-Pack')
        self.assertEqual((entry['tag'], entry['commit'], entry['assets']), ('pack-v2.0.0', 'a' * 40, {'x': 'y'}))

    def test_publisher_key_is_the_raw_public_key(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        key = Ed25519PrivateKey.generate()
        with tempfile.TemporaryDirectory() as directory:
            pem = Path(directory) / 'key.pem'
            pem.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption()))
            encoded = local_release.publisher_key(pem)
        raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.assertEqual(base64.urlsafe_b64decode(encoded + '='), raw)


if __name__ == '__main__':
    unittest.main()
