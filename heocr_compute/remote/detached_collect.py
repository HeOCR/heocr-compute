"""Collect an immutable, verified detached CPU result archive."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from . import hf_job
from .api import load_hf_token
from .hf_train import settle_collection
from .manifest import sha256_file


def collect(a, api, ledger):
    run_id = a.run_id
    hf_job.require(hf_job.matches(hf_job.RUN_ID, run_id), 'invalid run ID')
    run = ledger.runs().get(run_id, {})
    reserve = run.get('reserve', {})
    hf_job.require(reserve.get('detached_cpu') and reserve.get('account') == ledger.account,
                   'unknown detached CPU reservation for this account')
    pod_id = run.get('pod', {}).get('pod_id')
    hf_job.require(pod_id is not None, 'reservation has no confirmed pod ID')
    pod = api.get_pod(pod_id)
    if pod and pod.get('status') != 'TERMINATED':
        print(f'Pod {pod_id} still exists; collect after teardown.')
        return 1
    results = Path(a.results or reserve.get('results') or '~/heocr-remote/results').expanduser()
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.detached-collect-', dir=results) as temp:
        root = Path(temp)
        hub = hf_job.Hub(load_hf_token(), root / 'cache')
        output = reserve['output']
        revision = hub.private_revision(output)
        prefix = f'runs/{run_id}'
        path = hub.find_receipt(output, prefix, revision)
        if path is None:
            settle_collection(api, ledger, run_id, run, pod_id, revision, None)
            print('Pod is gone but no private receipt was found.')
            return 1
        receipt = json.loads(path.read_bytes())
        hf_job.require(isinstance(receipt, dict) and receipt.get('schema') == 'heocr_detached_cpu.v1'
                       and receipt.get('run_id') == run_id and receipt.get('pod_id') == pod_id
                       and receipt.get('status') in ('ok', 'job_failed', 'timeout')
                       and type(receipt.get('exit_code')) is int, 'invalid detached receipt')
        entries = receipt.get('files')
        archive_info = receipt.get('archive')
        hf_job.require(isinstance(entries, list) and isinstance(archive_info, dict)
                       and type(archive_info.get('size')) is int and 0 < archive_info['size'] <= (3 << 30)
                       and hf_job.matches(hf_job.SHA, archive_info.get('sha256')), 'invalid archive receipt')
        names = set()
        for item in entries:
            hf_job.require(isinstance(item, dict) and set(item) == {'name', 'size', 'sha256'}, 'invalid file record')
            name = item['name']
            p = PurePosixPath(name) if isinstance(name, str) else PurePosixPath('/')
            hf_job.require(not p.is_absolute() and bool(p.parts) and '..' not in p.parts and str(p) == name
                           and '\\' not in name and name not in names and name != 'SHA256SUMS'
                           and type(item['size']) is int and 0 <= item['size'] <= (2 << 30)
                           and hf_job.matches(hf_job.SHA, item['sha256']), 'unsafe file record')
            names.add(name)
        hf_job.require('exit_code' in names and sum(x['size'] for x in entries) <= (2 << 30), 'invalid output size')
        archive = hub.download(output, f'{prefix}/results.tar', revision, archive_info['size'])
        hf_job.verify_file(archive, archive_info['size'], archive_info['sha256'])
        stage = root / 'result'
        stage.mkdir()
        with tarfile.open(archive, 'r:') as tar:
            members = tar.getmembers()
            hf_job.require(len(members) == len(entries) and {m.name for m in members} == names
                           and all(m.isfile() for m in members), 'unsafe archive contents')
            for item in entries:
                member = tar.getmember(item['name'])
                hf_job.require(member.size == item['size'], 'archive file size differs')
                target = stage / item['name']
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                hf_job.verify_file(target, item['size'], item['sha256'])
        hf_job.require((stage / 'exit_code').read_text().strip() == str(receipt['exit_code']), 'exit code differs')
        (stage / 'SHA256SUMS').write_text(''.join(f"{x['sha256']}  {x['name']}\n" for x in entries))
        dest = results / run_id
        if dest.exists():
            hf_job.require((dest / 'SHA256SUMS').is_file()
                           and (dest / 'SHA256SUMS').read_bytes() == (stage / 'SHA256SUMS').read_bytes(),
                           'existing result directory differs')
            for item in entries:
                hf_job.verify_file(dest / item['name'], item['size'], item['sha256'])
        else:
            stage.rename(dest)
    settle_collection(api, ledger, run_id, run, pod_id, revision, receipt)
    print(f"Collected {len(entries)} verified files into {dest}; exit code {receipt['exit_code']}.")
    return 0 if receipt['status'] == 'ok' else 1
