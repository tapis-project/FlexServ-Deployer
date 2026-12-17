#!/usr/bin/env python3
"""Verify component identities and Pack data without executing source hooks.

Reads the releases download_component_releases.py fetched:
  gateway/  flexserv-gateway-linux-<arch>.tar.gz, flexserv-workbench.tar.gz and build evidence
  fcs/      fcs-linux-<arch>.tar.gz (fcs and liball_smi_amd.so) and build evidence
  pack/     the official v2 packs (`<root>-pack.zip` or `.vsix`) and pack-source.json
and writes, under --output, binaries/ (only the expected executables, unpacked), workbench/ and
revisions.json. Packs are checked here but not copied: the bundle names the Pack release.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile

ARCHES = (('amd64', 'linux-x86_64'), ('arm64', 'linux-aarch64'))
# component, artifact prefix, executable in the package, companion libraries in the package
COMPONENTS = (
    ('gateway', 'flexserv-gateway', 'flexserv-gateway', ()),
    ('fcs', 'fcs', 'fcs', ('liball_smi_amd.so',)),
)
WORKBENCH = 'flexserv-workbench.tar.gz'
PACK_INVENTORY = 'pack.yaml'
PACK_SUFFIXES = ('.zip', '.vsix')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_package(path, package, wanted):
    """The bytes of `package/<name>` for each name in `wanted`; reject links and stray paths."""
    found = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive.getmembers():
            name = member.name.rstrip('/')
            if name != package and not name.startswith(package + '/'):
                raise ValueError(f'{path.name}: entry outside {package}/: {member.name}')
            if not (member.isdir() or member.isfile()):
                raise ValueError(f'{path.name}: link or special entry: {member.name}')
            relative = name[len(package) + 1:]
            if member.isfile() and relative in wanted:
                found[relative] = archive.extractfile(member).read()
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise ValueError(f'{path.name}: missing {", ".join(missing)}')
    return found


def read_pack(path):
    """Check a bounded, regular-file v2 pack archive; return the path of its one inventory.

    A pack holds exactly one namespace `pack.yaml`; a `.vsix` keeps the pack under `extension/fcs/`.
    """
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 4096 or sum(e.file_size for e in entries) > 67108864:
            raise ValueError('Pack exceeds size/file limits')
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate Pack member')
        for entry in entries:
            mode = entry.external_attr >> 16
            if (not re.fullmatch(r'[A-Za-z0-9_.@+\[\]/-]+', entry.filename)
                    or PurePosixPath(entry.filename).is_absolute()
                    or any(p in ('', '.', '..') for p in entry.filename.rstrip('/').split('/'))
                    or (not entry.is_dir() and stat.S_IFMT(mode) not in (0, stat.S_IFREG))):
                raise ValueError('Unsafe Pack member: ' + entry.filename)
    inventories = [name for name in names if name.rsplit('/', 1)[-1] == PACK_INVENTORY]
    if len(inventories) != 1 or '/' not in inventories[0]:
        raise ValueError('Not a v2 pack archive: ' + path.name)
    if path.suffix == '.vsix' and not inventories[0].startswith('extension/fcs/'):
        raise ValueError('Pack is not under extension/fcs/ in ' + path.name)
    return inventories[0]


def prepare(downloads, output, deployer_commit):
    """Cross-check source sidecars before making files eligible for final assembly."""
    metadata = json.loads((downloads / 'resolved.json').read_text())
    binaries = output / 'binaries'
    binaries.mkdir(parents=True, exist_ok=False)
    site_configs = set()
    for component, prefix, executable, libraries in COMPONENTS:
        directory, selected = downloads / component, metadata[component]
        versions, abi, toolchains = set(), {}, {}
        for arch, platform in ARCHES:
            stem = directory / (prefix + '-' + platform)
            if Path(str(stem) + '-source.txt').read_text().strip() != selected['commit']:
                raise ValueError('Binary source revision mismatch: ' + component)
            versions.add(Path(str(stem) + '-version.txt').read_text().strip())
            abi[platform] = json.loads(Path(str(stem) + '-abi.json').read_text())
            toolchains[platform] = Path(str(stem) + '-rust.txt').read_text().strip()
            # Runtime-configured releases omit this sidecar on both architectures.
            pin = Path(str(stem) + '-site-config-commit.txt')
            site_configs.add(pin.read_text().strip() if pin.exists() else None)
            if abi[platform]['architecture'] != arch:
                raise ValueError('Binary ABI architecture mismatch: ' + component)
            package = f'{prefix}-linux-{arch}'
            files = read_package(directory / (package + '.tar.gz'), package, (executable, 'BUILD.txt', *libraries))
            build = dict(line.split(': ', 1) for line in files['BUILD.txt'].decode().splitlines() if ': ' in line)
            if build.get('source') != selected['commit']:
                raise ValueError('Package source revision mismatch: ' + package)
            abi[platform]['sha256'] = sha256(files[executable])
            (binaries / f'{prefix}-{arch}.bin').write_bytes(files[executable])
            for library in libraries:
                stem_name, suffix = library.rsplit('.', 1)
                (binaries / f'{stem_name}-{arch}.{suffix}').write_bytes(files[library])
        if len(versions) != 1 or not next(iter(versions)):
            raise ValueError('Architecture versions disagree: ' + component)
        selected.update(version=versions.pop(), abi=abi, toolchains=toolchains)
    if len(site_configs) != 1:
        raise ValueError('Components were built against different site configurations')
    if None not in site_configs:
        for component, *_ in COMPONENTS:
            metadata[component]['site_config_commit'] = next(iter(site_configs))
    workbench = downloads / 'gateway' / WORKBENCH
    if not workbench.is_file():
        raise ValueError('Gateway release has no workbench')
    (output / 'workbench').mkdir()
    shutil.copyfile(workbench, output / 'workbench' / WORKBENCH)
    metadata['gateway']['workbench_sha256'] = sha256(workbench.read_bytes())
    source = json.loads((downloads / 'pack/pack-source.json').read_text())
    if source['commit'] != metadata['pack']['commit'] or source['repository'] != metadata['pack']['repository']:
        raise ValueError('Pack source revision mismatch')
    listed = source.get('packs') or {}
    released = {p.name for p in (downloads / 'pack').iterdir() if p.suffix in PACK_SUFFIXES and p.name.endswith(
        tuple('-pack' + suffix for suffix in PACK_SUFFIXES))}
    if not listed or set(listed) != released:
        raise ValueError('Official packs differ from pack-source.json')
    for name in sorted(listed):
        read_pack(downloads / 'pack' / name)
        if not {'id', 'version', 'publisher'} <= set(listed[name]):
            raise ValueError('Pack release entry lacks id, version or publisher: ' + name)
    metadata['pack'].update(packs=listed)
    metadata['deployer'] = dict(repository='tapis-project/FlexServ-Deployer', commit=deployer_commit)
    (output / 'revisions.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    """Consume only verified release files; preserve provenance for BUILD.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    prepare(args.downloads, args.output, commit)


if __name__ == '__main__':
    main()
