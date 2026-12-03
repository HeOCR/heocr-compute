"""Pod-side supervisor for an SSH-staged CPU job and private Hub return."""
from __future__ import annotations

import datetime as dt
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import time

from . import hf_job


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def supervise(root, settings, hub, *, clock=time.time, sleep=time.sleep):
    output = settings['output']
    hub.private_revision(output)
    remaining = settings['deadline'] - clock() - settings['return_seconds']
    if remaining <= 0:
        raise ValueError('no time remains for the job and return')
    allowed = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH')
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    with (root / 'out/job.log').open('wb') as log:
        child = subprocess.Popen(['bash', '-lc', settings['cmd']], cwd=root, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        (root / 'detached.ready').touch()
        # Keep the heartbeat observable for a fast job, but do not depend on the Mac.
        ack_deadline = min(settings['deadline'] - settings['return_seconds'], clock() + 30)
        while not (root / 'detached.ack').exists() and clock() < ack_deadline:
            sleep(min(1, max(0, ack_deadline - clock())))
        remaining = max(0, settings['deadline'] - clock() - settings['return_seconds'])
        try:
            child.wait(timeout=remaining)
            code = child.returncode
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124
    (root / 'exit_code').write_text(str(code) + '\n')
    # Freeze only the same returnable regular files as the attached runner. Reject links.
    from .runner import returnable
    paths = []
    for path in sorted((root / 'out').rglob('*')):
        if path.is_symlink():
            raise ValueError('output contains a symbolic link')
        if not path.is_file():
            continue
        rel = path.relative_to(root / 'out').as_posix()
        if returnable(rel, settings['pulls'], settings['pull_intermediate']):
            continue
        sha = digest(path)
        candidates = (Path('/heocr/out') / rel, Path(settings['local_results']) / rel)
        denied = any(any(candidate == Path(d) or Path(d) in candidate.parents for d in settings['deny_paths'])
                     or any(fnmatch.fnmatchcase(str(candidate).lower(), g) for g in settings['deny_globs'])
                     for candidate in candidates)
        if sha in settings['deny_hashes'] or denied:
            raise ValueError('output matches the denylist')
        if rel in ('exit_code', 'SHA256SUMS'):
            raise ValueError('output collides with return metadata')
        paths.append((path, rel, sha, path.stat().st_size))
    if sum(p[3] for p in paths) > settings['max_bytes']:
        raise ValueError('outputs exceed the configured return limit')
    exit_path = root / 'exit_code'
    paths.append((exit_path, 'exit_code', digest(exit_path), exit_path.stat().st_size))
    archive = root / 'results.tar'
    with tarfile.open(archive, 'w') as tar:
        for path, rel, sha, size in paths:
            tar.add(path, arcname=rel, recursive=False)
            if path.stat().st_size != size or digest(path) != sha:
                raise ValueError('output changed during archiving')
    receipt = {'schema': 'heocr_detached_cpu.v1', 'run_id': settings['run_id'],
               'pod_id': settings['pod_id'], 'status': 'ok' if code == 0 else 'timeout' if code == 124 else 'job_failed',
               'exit_code': code, 'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'archive': {'size': archive.stat().st_size, 'sha256': digest(archive)},
               'files': [{'name': rel, 'size': size, 'sha256': sha} for _, rel, sha, size in paths]}
    while clock() < settings['deadline']:
        try:
            hub.commit(output, 'runs/' + settings['run_id'], receipt, [archive])
            return receipt
        except hf_job.PublishError:
            sleep(min(30, max(0, settings['deadline'] - clock())))
    return None


def main():
    root = Path('/heocr')
    settings = json.loads((root / 'detached.json').read_text())
    # SSH does not inherit the container environment. Read the managed secret from PID 1;
    # never write it to disk or put it in a process argument.
    env = dict(part.split(b'=', 1) for part in Path('/proc/1/environ').read_bytes().split(b'\0') if b'=' in part)
    token = env.get(b'HEOCR_HF_TOKEN', b'').decode()
    hf_job.require(token.startswith('hf_') and token[3:].isalnum(), 'missing Hub environment secret')
    hub = hf_job.Hub(token, root / 'hub-cache')
    try:
        supervise(root, settings, hub)
    finally:
        subprocess.run(['sh', str(root / 'deadman.sh'), 'now'], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


if __name__ == '__main__':
    main()
