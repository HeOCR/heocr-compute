import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from urllib.parse import urlencode, urlsplit
from unittest import mock

from heocr_compute.remote import r2_archive
from heocr_compute.remote import r2_archive_worker as worker
from heocr_compute.remote.ledger import Ledger
from heocr_compute.remote.policy import Policy, Refused

RUN_ID = "20261125-120000-abcd"
SCOPE = {"account": "1" * 32, "bucket": "invented-private-output", "max_bytes": 20_480}
TRAIN_PIN = {"account": "1" * 32, "transport": "r2", "path": "invented/train.tar",
             "target": "train.tar", "size": 110, "sha256": "4" * 64}


def urls():
    now = dt.datetime.now(dt.timezone.utc)
    routes = {}
    for name in (worker.ARCHIVE, worker.RECEIPT):
        routes[name] = {}
        for method, operation in zip(worker.OPERATIONS, ("PutObject", "HeadObject", "GetObject")):
            query = {
                "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
                "X-Amz-Credential": f"{'2' * 32}/{now:%Y%m%d}/auto/s3/aws4_request",
                "X-Amz-Date": f"{now:%Y%m%dT%H%M%SZ}",
                "X-Amz-Expires": 3600,
                "X-Amz-SignedHeaders": worker.PUT_SIGNED if method == "PUT" else "host",
                "X-Amz-Signature": "3" * 64,
                "x-id": operation,
            }
            key = worker.object_key(RUN_ID, name)
            routes[name][method] = (
                f"https://{SCOPE['account']}.r2.cloudflarestorage.com/{SCOPE['bucket']}/{key}?{urlencode(query)}"
            )
    return routes


class FakeR2:
    def __init__(self, corrupt=False, wrong_head=False):
        self.calls, self.objects = [], {}
        self.corrupt = corrupt
        self.wrong_head = wrong_head

    def open(self, request, *, timeout):
        method, name = request.get_method(), urlsplit(request.full_url).path.rsplit("/", 1)[1]
        self.calls.append((method, name))
        if method == "PUT":
            data = request.data
            self.objects[name] = data if isinstance(data, bytes) else data.read()
            assert request.get_header("If-none-match") == "*"
            assert request.get_header("Content-length") == str(len(self.objects[name]))
        data = self.objects[name]
        length = len(data) + (self.wrong_head and method == "HEAD")
        if self.corrupt and method == "GET":
            data = b"!" + data[1:]
        response = io.BytesIO(data if method == "GET" else b"")
        response.status = 200
        response.headers = {"Content-Length": str(length)}
        return response


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "out").mkdir()
        self.archive = self.root / "out" / worker.ARCHIVE
        self.settings = {
            "scope": SCOPE, "urls": urls(), "run_id": RUN_ID, "pod_id": "invented-pod",
            "seconds": 60, "cmd": "bash in/render.sh",
        }
        with tarfile.open(self.archive, "w") as archive:
            member = tarfile.TarInfo("synthetic.txt")
            data = b"invented synthetic example"
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

    def test_publish_checks_both_exact_objects_in_order(self):
        opener = FakeR2()
        worker.publish(self.root, self.settings, opener)
        self.assertEqual(opener.calls, [(method, name) for name in (worker.ARCHIVE, worker.RECEIPT)
                                        for method in worker.OPERATIONS])
        manifest = self.root / worker.RECEIPT
        manifest.write_bytes(opener.objects[worker.RECEIPT])
        receipt = r2_archive.validated_receipt(manifest, RUN_ID, "invented-pod", SCOPE["max_bytes"])
        self.assertEqual(receipt["size"], self.archive.stat().st_size)
        self.assertEqual(receipt["sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "reserved run"):
            r2_archive.validated_receipt(manifest, RUN_ID, "another-pod", SCOPE["max_bytes"])

    def test_failed_head_or_same_size_corruption_does_not_publish_manifest(self):
        for opener in (FakeR2(wrong_head=True), FakeR2(corrupt=True)):
            with self.subTest(opener=opener):
                with self.assertRaisesRegex(ValueError, "HEAD size|SHA-256"):
                    worker.publish(self.root, self.settings, opener)
                self.assertEqual(set(opener.objects), {worker.ARCHIVE})

    def test_rejects_wrong_object_or_method_before_network(self):
        for replacement in (self.settings["urls"][worker.RECEIPT]["HEAD"],
                            self.settings["urls"][worker.ARCHIVE]["GET"]):
            with self.subTest():
                signed = urls()
                signed[worker.ARCHIVE]["HEAD"] = replacement
                opener = FakeR2()
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    worker.publish(self.root, {**self.settings, "urls": signed}, opener)
                self.assertEqual(opener.calls, [])

    def test_rejects_traversal_empty_or_invalid_tar(self):
        with tarfile.open(self.archive, "w"):
            pass
        with self.assertRaisesRegex(ValueError, "at least one"):
            worker.archive_size(self.archive, SCOPE["max_bytes"])
        with tarfile.open(self.archive, "w") as archive:
            archive.addfile(tarfile.TarInfo("../escape"))
        with self.assertRaisesRegex(ValueError, "unsafe"):
            worker.archive_size(self.archive, SCOPE["max_bytes"])
        self.archive.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "uncompressed tar"):
            worker.archive_size(self.archive, SCOPE["max_bytes"])

    def test_collection_never_exposes_corrupt_bytes_and_is_idempotent(self):
        opener = FakeR2()
        worker.publish(self.root, self.settings, opener)
        objects = dict(opener.objects)
        ledger = Ledger(self.root / "ledger.jsonl", account="invented")
        now = dt.datetime.now(dt.timezone.utc)
        ledger.reserve(RUN_ID, pod_type="cpu", r2_archive=SCOPE, output={"transport": "r2"},
                       date=(now - dt.timedelta(minutes=1)).isoformat(),
                       deadman_utc=(now + dt.timedelta(minutes=1)).isoformat())
        ledger.pod(RUN_ID, pod_id="invented-pod")
        store = object.__new__(r2_archive.ArchiveStore)
        store.scope = SCOPE

        def get_object(*, Bucket, Key):
            name = Key.rsplit("/", 1)[1]
            self.assertEqual(Bucket, SCOPE["bucket"])
            self.assertEqual(Key, worker.object_key(RUN_ID, name))
            raw = objects[name]
            return {"ContentLength": len(raw), "Body": io.BytesIO(raw)}

        store.client = SimpleNamespace(get_object=get_object)
        api = SimpleNamespace(get_pod=mock.Mock(return_value={"id": "invented-pod", "status": "RUNNING"}),
                              billed_usd=mock.Mock(return_value=0.02))
        output = self.root / "results"
        dest = output / RUN_ID
        with mock.patch.object(r2_archive, "ArchiveStore", return_value=store), mock.patch.dict(
            "sys.modules", {"botocore.exceptions": SimpleNamespace(ClientError=type("ClientError", (Exception,), {}))}
        ):
            with self.assertRaisesRegex(ValueError, "after the exact pod is gone"):
                r2_archive.collect(api, ledger, RUN_ID, "invented", output)
            api.get_pod.return_value = None
            original = objects[worker.ARCHIVE]
            objects[worker.ARCHIVE] = b"!" + original[1:]
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r2_archive.collect(api, ledger, RUN_ID, "invented", output)
            self.assertEqual(list(output.iterdir()), [])
            objects[worker.ARCHIVE] = original
            for _ in range(2):
                self.assertEqual(r2_archive.collect(api, ledger, RUN_ID, "invented", output, out=lambda _: None), 0)
            self.assertEqual((dest / worker.ARCHIVE).read_bytes(), original)
            self.assertEqual((dest / worker.RECEIPT).read_bytes(), objects[worker.RECEIPT])
            self.assertEqual(ledger.runs()[RUN_ID]["final"]["status"], "ok")
            self.assertEqual(api.billed_usd.call_count, 1)

    def test_a_banned_starting_weight_on_the_pod_stops_before_the_recipe(self):
        checker = ("import pathlib, sys\n"
                   "text = ''.join(q.read_text() for a in sys.argv[1:] for q in pathlib.Path(a).rglob('*') if q.is_file())\n"
                   "sys.exit('banned' in text)\n")
        (self.root / "in").mkdir()
        real = worker.subprocess.run
        for content, started in (("invented clean weights", True), ("invented banned weights", False)):
            with self.subTest(content):
                (self.root / "in" / "start.pt").write_text(content)
                (self.root / ".archive-secret").write_text(json.dumps(
                    {**self.settings, "start_check": {"check_start.py": checker, "BANNED_WEIGHTS.tsv": "sha256\n"}}))
                calls = []

                def run(args, **kwargs):
                    calls.append(args[0])
                    if args[0] not in ("timeout", "sh"):
                        return real(args, **kwargs)

                with mock.patch.object(worker.subprocess, "run", run), mock.patch.object(worker, "publish") as publish, \
                        mock.patch("builtins.print"):
                    self.assertEqual(worker.supervise(self.root), 0 if started else 1)
                self.assertEqual("timeout" in calls, started)
                self.assertEqual(publish.called, started)
                self.assertEqual(calls[-1], "sh")                  # the pod ends itself either way
                (self.root / "archive.ready").unlink()
                shutil.rmtree(self.root / "start-check")

    def test_supervisor_unlinks_secret_before_child_and_terminates_after_publish(self):
        secret = self.root / ".archive-secret"
        secret.write_text(json.dumps(self.settings))
        events = []

        def run(args, **kwargs):
            if args[0] == "timeout":
                self.assertFalse(secret.exists())
                self.assertTrue((self.root / "archive.ready").exists())
                self.assertNotIn("INVENTED_SECRET", kwargs["env"])
                events.append("render")
            else:
                self.assertEqual(args, ["sh", str(self.root / "deadman.sh"), "now"])
                self.assertFalse(kwargs["check"])
                events.append("terminate")

        with mock.patch.dict(worker.os.environ, {"INVENTED_SECRET": "dummy"}), (
            mock.patch.object(worker.subprocess, "run", side_effect=run)
        ), mock.patch.object(worker, "publish", side_effect=lambda *_: events.append("publish")):
            self.assertEqual(worker.supervise(self.root), 0)
        self.assertEqual(events, ["render", "publish", "terminate"])

    def test_train_archive_pins_check_denylist_and_total_budget(self):
        path = self.root / "pins.json"
        path.write_text(json.dumps([TRAIN_PIN]))
        self.assertEqual(r2_archive.train_inputs(path, Policy(), max_bytes=120), [TRAIN_PIN])
        with self.assertRaisesRegex(ValueError, "fit the input cap"):
            r2_archive.train_inputs(path, Policy(), max_bytes=109)
        with self.assertRaises(Refused):
            r2_archive.train_inputs(path, Policy(deny_hashes=frozenset({TRAIN_PIN["sha256"]})), max_bytes=120)
        path.write_text(json.dumps([{**TRAIN_PIN, "target": "../train.tar"}]))
        with self.assertRaisesRegex(ValueError, "archive name"):
            r2_archive.train_inputs(path, Policy(), max_bytes=120)

    def test_train_archive_pin_count_edge_is_800(self):
        def pins(count):
            return [{**TRAIN_PIN, "target": f"train-{n}.tar"} for n in range(count)]

        path = self.root / "pins.json"
        path.write_text(json.dumps(pins(800)))
        self.assertEqual(len(r2_archive.train_inputs(path, Policy(), max_bytes=10**9)), 800)
        # the whole file stays under the 512 KiB cap
        self.assertLess(path.stat().st_size, 512 * 1024)
        path.write_text(json.dumps(pins(801)))
        with self.assertRaisesRegex(ValueError, "one to 800"):
            r2_archive.train_inputs(path, Policy(), max_bytes=10**9)
        # the byte total still applies at 800
        path.write_text(json.dumps(pins(800)))
        with self.assertRaisesRegex(ValueError, "fit the input cap"):
            r2_archive.train_inputs(path, Policy(), max_bytes=800 * TRAIN_PIN["size"] - 1)
        path.write_text(" " * (512 * 1024 + 1))
        with self.assertRaisesRegex(ValueError, "exceeds 512 KiB"):
            r2_archive.train_inputs(path, Policy(), max_bytes=10**9)

    def test_800_pins_go_through_the_whole_archive_path(self):
        """Dry run without R2 or a pod: pin file, signing, URL JSON, settings file (the SSH stdin payload), worker read."""
        from urllib.parse import urlencode
        from heocr_compute.remote import r2_input

        pins = [{**TRAIN_PIN, "path": f"invented/shard-{n:04d}-{'x' * 40}.tar", "target": f"shard-{n:04d}.tar"}
                for n in range(800)]
        path = self.root / "pins.json"
        path.write_text(json.dumps(pins))
        self.assertEqual(r2_archive.train_inputs(path, Policy(), max_bytes=10**9), pins)
        now = dt.datetime.now(dt.timezone.utc)

        def presign(operation, Params, ExpiresIn):
            query = urlencode({
                "X-Amz-Algorithm": "AWS4-HMAC-SHA256", "X-Amz-Credential": f"{'2' * 32}/{now:%Y%m%d}/auto/s3/aws4_request",
                "X-Amz-Date": f"{now:%Y%m%dT%H%M%SZ}", "X-Amz-Expires": ExpiresIn, "X-Amz-SignedHeaders": "host",
                "X-Amz-Signature": "3" * 64})
            return f"https://{TRAIN_PIN['account']}.r2.cloudflarestorage.com/{Params['Bucket']}/{Params['Key']}?{query}"

        fake = mock.Mock(bucket=r2_input.BUCKET)
        fake.client.generate_presigned_url.side_effect = presign
        with mock.patch("heocr_compute.remote.r2_output.LocalR2", return_value=fake):
            input_urls = r2_archive.train_input_urls(pins, lifetime=3600, now=now)
        self.assertEqual(len(input_urls), 800)
        size = len(json.dumps(input_urls))
        self.assertGreater(size, 64 * 1024)          # past the old cap
        self.assertLess(size, r2_input.ARCHIVE_URLS_BYTES)
        # the pod-env route keeps its 64 KiB cap
        with self.assertRaisesRegex(ValueError, "supply exactly"):
            r2_input.read_urls({"inputs": pins}, json.dumps(input_urls), now=now)
        # the settings file the launcher sends over SSH stdin, as the worker reads it
        settings = {"scope": SCOPE, "urls": {}, "run_id": RUN_ID, "pod_id": "pod", "seconds": 3000, "cmd": "true",
                    "inputs": pins, "input_urls": input_urls}
        raw = json.dumps(settings)
        self.assertLess(len(raw), worker.SETTINGS_LIMIT)
        again = json.loads(raw)
        self.assertEqual(r2_input.read_urls({"inputs": again["inputs"]}, json.dumps(again["input_urls"]), now=now,
                                            min_remaining=3000, max_bytes=r2_input.ARCHIVE_URLS_BYTES), input_urls)
        # edge: one byte over the archive cap is refused
        over = json.dumps(input_urls) + " " * (r2_input.ARCHIVE_URLS_BYTES - size + 1)
        with self.assertRaisesRegex(ValueError, "supply exactly"):
            r2_input.read_urls({"inputs": pins}, over, now=now, max_bytes=r2_input.ARCHIVE_URLS_BYTES)

    def test_archive_child_sees_verified_inputs_without_signed_urls(self):
        secret = self.root / ".archive-secret"
        source = urls()[worker.ARCHIVE]["GET"]
        get = source.replace("invented-private-output/runs/" + RUN_ID + "/output.tar",
                             "heocr-train-private/invented/train.tar")
        secret.write_text(json.dumps({**self.settings, "inputs": [TRAIN_PIN], "input_urls": {"train.tar": get}}))
        events = []

        def download(pin, url, target):
            self.assertFalse(secret.exists())
            self.assertEqual((pin, url), (TRAIN_PIN, get))
            target.write_bytes(b"invented verified input")
            events.append("download")

        def run(args, **kwargs):
            if args[0] == "timeout":
                self.assertEqual((self.root / "r2-in/train.tar").read_bytes(), b"invented verified input")
                self.assertNotIn(get, str(kwargs["env"]))
                events.append("render")
            else:
                events.append("terminate")

        with (mock.patch.object(worker.r2_input, "download", side_effect=download),
              mock.patch.object(worker.subprocess, "run", side_effect=run), mock.patch.object(worker, "publish")):
            self.assertEqual(worker.supervise(self.root), 0)
        self.assertEqual(events, ["download", "render", "terminate"])
