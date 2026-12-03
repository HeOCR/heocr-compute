"""Offline lifecycle tests for detached CPU runs and Hub collection."""
import datetime as dt
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from heocr_compute.remote import detached_collect, detached_worker, hf_job
from test_runner import FakeRemote, OUT, RunnerTest


class RunnerDetachedTest(RunnerTest):
    def test_handoff_survives_dead_launcher(self):
        remote = FakeRemote(dict(OUT))
        result = self.make(remote).run(self.spec(detached=True, hf_secret='INVENTED', hf_repo='HeOCR/invented'))
        self.assertEqual(result['status'], 'detached_running', result)
        state = self.ledger.runs()[result['run_id']]
        self.assertTrue(state['reserve']['autonomous'])
        self.assertTrue(state['reserve']['detached_cpu'])
        self.assertEqual(self.api.created[0]['env']['HEOCR_HF_TOKEN'], '{{ RUNPOD_SECRET_INVENTED }}')
        self.assertTrue(any('detached.ready' in c for c in remote.commands))
        self.assertFalse(self.api.terminated)
        from heocr_compute.remote.runner import sweep
        self.assertEqual(sweep(self.api, self.ledger, now=lambda: self.ledger.now(), pid_alive=lambda _: False,
                               sleep=self.clock.sleep, out=lambda *_: None), [])

    def test_startup_without_heartbeat_terminates(self):
        remote = FakeRemote(dict(OUT))
        real = remote.run
        def run(command, **kw):
            if 'detached.ready' in command:
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            return real(command, **kw)
        remote.run = run
        result = self.make(remote).run(self.spec(detached=True, hf_secret='INVENTED', hf_repo='HeOCR/invented'))
        self.assertEqual(result['status'], 'error')
        self.assertEqual(self.api.terminated, ['pod1'])


class Hub:
    def __init__(self, root, failures=0):
        self.root, self.failures, self.calls = root, failures, 0
    def private_revision(self, output):
        return 'a' * 40
    def commit(self, output, prefix, receipt, files):
        self.calls += 1
        if self.calls <= self.failures:
            raise hf_job.PublishError('offline failure')
        self.receipt = receipt
        self.archive = files[0]
    def find_receipt(self, output, prefix, revision):
        p = self.root / 'receipt.json'
        p.write_text(json.dumps(self.receipt))
        return p
    def download(self, output, name, revision, size):
        return self.archive


class DetachedWorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'out').mkdir()
        (self.root / 'out' / 'pod.json').write_text('{}')
        (self.root / 'detached.ack').touch()
        self.settings = dict(output={'repo': 'HeOCR/invented', 'type': 'dataset'}, run_id='20261118-120000-abcd',
                             pod_id='pod1', cmd='echo example > out/result.txt', deadline=time.time() + 610,
                             return_seconds=600, pulls=['**'], pull_intermediate=False, max_bytes=1 << 20,
                             deny_hashes=[], deny_globs=[], deny_paths=[], local_results=str(self.root / 'results'))
        self.hub = Hub(self.root)
    def tearDown(self):
        self.tmp.cleanup()
    def test_success_and_failure(self):
        for cmd, expected, code in [('echo example > out/result.txt', 'ok', 0), ('exit 7', 'job_failed', 7)]:
            self.settings['cmd'] = cmd
            receipt = detached_worker.supervise(self.root, self.settings, self.hub)
            self.assertEqual((receipt['status'], receipt['exit_code']), (expected, code))
            self.assertTrue(any(x['name'] == 'job.log' for x in receipt['files']))
            self.assertTrue(any(x['name'] == 'exit_code' for x in receipt['files']))
    def test_hour_limit(self):
        self.settings.update(cmd='sleep 5', deadline=time.time() + 600.1)
        receipt = detached_worker.supervise(self.root, self.settings, self.hub)
        self.assertEqual((receipt['status'], receipt['exit_code']), ('timeout', 124))
    def test_upload_retries(self):
        self.hub.failures = 1
        receipt = detached_worker.supervise(self.root, self.settings, self.hub, sleep=lambda _: None)
        self.assertEqual(receipt['status'], 'ok')
        self.assertEqual(self.hub.calls, 2)
    def test_denylisted_result_is_not_published(self):
        self.settings['deny_globs'] = ['*/result.txt']
        with self.assertRaisesRegex(ValueError, 'denylist'):
            detached_worker.supervise(self.root, self.settings, self.hub)
        self.assertEqual(self.hub.calls, 0)
    def test_collect_twice(self):
        from heocr_compute.remote.ledger import Ledger
        ledger = Ledger(self.root / 'spend.jsonl', account='invented')
        rid = self.settings['run_id']
        ledger.reserve(rid, autonomous=True, detached_cpu=True, output=self.settings['output'],
                       usd_est=1, pod_type='cpu', deadman_utc='2099-01-01T00:00:00+00:00')
        ledger.pod(rid, pod_id='pod1')
        detached_worker.supervise(self.root, self.settings, self.hub)
        api = SimpleNamespace(get_pod=lambda _: None, billed_usd=lambda *_: 0.1)
        args = SimpleNamespace(run_id=rid, results=str(self.root / 'results'))
        with mock.patch.object(detached_collect.hf_job, 'Hub', return_value=self.hub), \
             mock.patch.object(detached_collect, 'load_hf_token', return_value='invented'):
            self.assertEqual(detached_collect.collect(args, api, ledger), 0)
            self.assertEqual(detached_collect.collect(args, api, ledger), 0)
        self.assertEqual(len([e for e in ledger.events() if e['event'] == 'final']), 1)
        self.assertEqual((self.root / 'results' / rid / 'result.txt').read_text(), 'example\n')


if __name__ == '__main__':
    unittest.main()
