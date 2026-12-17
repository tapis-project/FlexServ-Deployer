#!/usr/bin/env python3
"""Assemble only declared runtime files; never execute downloaded source hooks.

Layout of the Tapis ZIP:
  tapisjob.manifest, app/, scripts/      job scripts from hpc_archive
  bin/flexserv-gateway-<arch>.bin        Gateway
  bin/fcs-<arch>.bin                     capability server
  bin/liball_smi_amd-<arch>.so           FCS AMD inventory companion (ALL_SMI_AMD_PLUGIN)
  workbench/flexserv-workbench.tar.gz    the VS Code based workbench the Gateway serves
  pack-tag.txt                           the Pack release the job fetches at startup
  BUILD.json, checksums.sha256
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import zipfile


ARCHES = ('amd64', 'arm64')
BINARIES = [f'{name}-{arch}.bin' for name in ('flexserv-gateway', 'fcs') for arch in ARCHES] + \
           [f'liball_smi_amd-{arch}.so' for arch in ARCHES]


def assemble(source, binaries, workbench, pack_tag, output, revisions):
    """Build a deterministic Tapis ZIP that identifies, but does not contain, Packs."""
    files = {'tapisjob.manifest': (source / 'tapisjob.manifest').read_bytes()}
    files.update({p.relative_to(source).as_posix(): p.read_bytes()
                  for prefix in ('app', 'scripts') for p in sorted((source / prefix).rglob('*')) if p.is_file()})
    for name in BINARIES:
        path=binaries/name
        if not path.is_file(): raise ValueError('Missing architecture binary: '+name)
        files['bin/'+name]=path.read_bytes()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', pack_tag):
        raise ValueError('Invalid Pack release tag')
    if revisions.get('pack', {}).get('tag') != pack_tag:
        raise ValueError('Pack tag does not match resolved release')
    files['site/packs.yaml'] = (source / 'site/packs.yaml').read_bytes()
    files['pack-tag.txt']=(pack_tag+'\n').encode()
    files['workbench/'+workbench.name]=workbench.read_bytes()
    if hashlib.sha256(files['workbench/'+workbench.name]).hexdigest()!=revisions.get('gateway',{}).get('workbench_sha256'):
        raise ValueError('Workbench does not match the resolved Gateway release')
    metadata=dict(schema_version=1,components=revisions,platforms={
        'amd64':{'platform':'linux-x86_64','target':'x86_64-unknown-linux-gnu','glibc_min':'2.28'},
        'arm64':{'platform':'linux-aarch64','target':'aarch64-unknown-linux-gnu','glibc_min':'2.28'}},
        rust_toolchains={name: detail.get('toolchains', {}) for name, detail in revisions.items()
                         if name in ('gateway', 'fcs')}, pack_release_tag=pack_tag)
    files['BUILD.json']=(json.dumps(metadata,indent=2)+'\n').encode()
    files['checksums.sha256']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in sorted(files.items())).encode()
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            entry=zipfile.ZipInfo(name,(1980,1,1,0,0,0));entry.create_system=3
            entry.external_attr=(stat.S_IFREG | (0o755 if name.endswith(('.sh','.bin')) else 0o644))<<16
            entry.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(entry,data)
    output.with_name(output.name+'.sha256').write_text(f'{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}\n')


def main():
    """Consume binaries built from the already resolved immutable source revisions."""
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','binaries','workbench','output','revisions'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pack-tag', required=True)
    args=parser.parse_args()
    assemble(args.source,args.binaries,args.workbench,args.pack_tag,args.output,json.loads(args.revisions.read_text()))


if __name__=='__main__': main()
