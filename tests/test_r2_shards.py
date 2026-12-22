import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from urllib.parse import urlencode, urlsplit
from unittest import mock

from heocr_compute.remote import r2_archive
from heocr_compute.remote import r2_archive_worker as worker

RUN_ID = "20261217-090000-beef"
SCOPE = {"account": "1" * 32, "bucket": "heocr-train-private", "prefix": "invented-render/", "max_shards": 3}


def shard_urls(scope=SCOPE, run_id=RUN_ID):
    now = dt.datetime.now(dt.timezone.utc)
    routes = {}
    for name in worker.shard_names(scope):
        routes[name] = {}
        for method, operation in (("PUT", "PutObject"), ("HEAD", "HeadObject")):
            query = {
                "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
                "X-Amz-Credential": f"{'2' * 32}/{now:%Y%m%d}/auto/s3/aws4_request",
                "X-Amz-Date": f"{now:%Y%m%dT%H%M%SZ}",
                "X-Amz-Expires": 3600,
                "X-Amz-SignedHeaders": worker.PUT_SIGNED if method == "PUT" else "host",
                "X-Amz-Signature": "3" * 64,
                "x-id": operation,
            }
            key = worker.shard_key(scope, run_id, name)
            routes[name][method] = (f"https://{scope['account']}.r2.cloudflarestorage.com/"
                                    f"{scope['bucket']}/{key}?{urlencode(query)}")
    return routes


def tar_bytes(text):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        data = text.encode()
        info = tarfile.TarInfo("page.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


class FakeR2:
    """Create-only object store answering PUT and HEAD with length and MD5 ETag."""

    def __init__(self, lose_answers=0):
        self.objects, self.calls, self.lose_answers = {}, [], lose_answers

    def open(self, request, *, timeout):
        method, key = request.get_method(), urlsplit(request.full_url).path.split("/", 2)[2]
        self.calls.append((method, key))
        if method == "PUT":
            assert request.get_header("If-none-match") == "*"
            data = request.data if isinstance(request.data, bytes) else request.data.read()
            assert request.get_header("Content-length") == str(len(data))
            if key in self.objects:
                raise worker.urllib.error.HTTPError(request.full_url, 412, "exists", {}, None)
            self.objects[key] = data
            if self.lose_answers:
                self.lose_answers -= 1
                raise OSError("answer lost")
        if method == "HEAD" and key not in self.objects:
            raise worker.urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)
        data = self.objects[key]
        response = io.BytesIO(b"")
        response.status = 200
        response.headers = {"Content-Length": str(len(data)), "ETag": f'"{hashlib.md5(data).hexdigest()}"'}
        return response


class ShardWorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "out").mkdir()
        (self.root / "out" / "job.log").write_text("invented log line\n")
        self.urls = shard_urls()
        self.settings = {"run_id": RUN_ID, "pod_id": "invented-pod", "shards": {"scope": SCOPE, "urls": self.urls}}
        self.r2 = FakeR2()

    def shards(self):
        return worker.Shards(self.root, self.settings, self.r2, sleep=lambda _: None)

    def test_urls_must_name_exactly_the_signed_shard_keys(self):
        worker.verify_shard_urls(SCOPE, RUN_ID, self.urls)
        extra = dict(self.urls, **{"shard-00003.tar": self.urls["shard-00000.tar"]})
        with self.assertRaisesRegex(ValueError, "exactly the signed"):
            worker.verify_shard_urls(SCOPE, RUN_ID, extra)
        with self.assertRaisesRegex(ValueError, "presigned R2 PUT"):
            worker.verify_shard_urls({**SCOPE, "prefix": "other/"}, RUN_ID, shard_urls({**SCOPE, "prefix": "invented-render/"}))
        with self.assertRaisesRegex(ValueError, "presigned R2"):
            worker.verify_shard_urls({**SCOPE, "bucket": "another-bucket"}, RUN_ID, self.urls)

    def test_finished_shards_upload_in_order_leave_the_pod_and_land_in_the_manifest(self):
        shards = self.shards()
        folder = self.root / "out" / worker.SHARDS
        (folder / "b.tar").write_bytes(tar_bytes("second"))
        (folder / "a.tar").write_bytes(tar_bytes("first"))
        (folder / ".c.tar.partial").write_bytes(b"still being written")
        shards.drain()
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [".c.tar.partial"])
        (folder / ".c.tar.partial").rename(folder / "c.tar")
        (folder / "c.tar").write_bytes(tar_bytes("third"))
        manifest = shards.finish()
        prefix = f"{SCOPE['prefix']}{RUN_ID}/"
        self.assertEqual([r["source"] for r in manifest["shards"]], ["a.tar", "b.tar", "c.tar"])
        self.assertEqual([r["key"] for r in manifest["shards"]], [prefix + f"shard-0000{i}.tar" for i in range(3)])
        for record, text in zip(manifest["shards"], ("first", "second", "third")):
            self.assertEqual(self.r2.objects[record["key"]], tar_bytes(text))
            self.assertEqual(record["sha256"], hashlib.sha256(tar_bytes(text)).hexdigest())
        self.assertEqual(manifest["count"], 3)
        self.assertEqual(manifest["bytes"], sum(len(tar_bytes(t)) for t in ("first", "second", "third")))
        stored = self.r2.objects[prefix + worker.SHARD_MANIFEST]
        self.assertEqual(json.loads(stored), manifest)
        self.assertEqual((self.root / "out" / worker.SHARD_MANIFEST).read_bytes(), stored)
        with tarfile.open(self.root / "out" / worker.ARCHIVE) as tar:
            self.assertEqual(sorted(tar.getnames()), ["job.log", worker.SHARD_MANIFEST])
        self.assertNotIn("X-Amz-Signature", stored.decode())
        self.assertEqual(list(folder.iterdir()), [])

    def test_a_lost_answer_is_confirmed_by_head_and_a_different_object_is_never_overwritten(self):
        self.r2.lose_answers = 1
        data = tar_bytes("first")
        methods = self.urls["shard-00000.tar"]
        worker.put_verified(self.r2, methods, data, len(data), hashlib.md5(data).hexdigest(), sleep=lambda _: None)
        other = tar_bytes("other")
        with self.assertRaisesRegex(ValueError, "different object"):
            worker.put_verified(self.r2, methods, other, len(other), hashlib.md5(other).hexdigest(), sleep=lambda _: None)

    def test_unexpected_entries_and_extra_shards_are_refused(self):
        folder = self.root / "out" / worker.SHARDS
        shards = self.shards()
        (folder / "notes.txt").write_text("not a tar")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            shards.drain()
        (folder / "notes.txt").unlink()
        (folder / "link.tar").symlink_to(self.root / "out" / "job.log")
        with self.assertRaisesRegex(ValueError, "regular tar"):
            shards.drain()
        (folder / "link.tar").unlink()
        for i in range(4):
            (folder / f"s{i}.tar").write_bytes(tar_bytes(str(i)))
        with self.assertRaisesRegex(ValueError, "more shards than were signed"):
            shards.drain()

    def test_no_shards_is_a_failed_run(self):
        with self.assertRaisesRegex(ValueError, "no shards"):
            self.shards().finish()

    def test_shards_upload_while_the_job_runs_and_a_failed_job_fails(self):
        events = []

        class Child:
            def __init__(self, code):
                self.code, self.waits = code, 0

            def wait(self, timeout=None):
                self.waits += 1
                if self.waits == 1:
                    raise subprocess.TimeoutExpired("job", timeout)
                return self.code

            def poll(self):
                return self.code if self.waits > 1 else None

            @property
            def returncode(self):
                return self.code

        class Drain:
            def drain(self):
                events.append("drain")

        for code in (0, 3):
            with mock.patch.object(worker.subprocess, "Popen", return_value=Child(code)):
                if code:
                    with self.assertRaises(subprocess.CalledProcessError):
                        worker.run_with_shards(["timeout", "1", "true"], Drain())
                else:
                    worker.run_with_shards(["timeout", "1", "true"], Drain())
        self.assertEqual(events, ["drain", "drain"])


class FakeClient:
    def __init__(self, objects):
        self.objects = objects

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, Bucket, Key):
        data = self.objects[Key]
        return {"ContentLength": len(data), "ETag": f'"{hashlib.md5(data).hexdigest()}"'}


class ShardStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "out").mkdir()
        (self.root / "out" / "job.log").write_text("invented log line\n")
        self.r2 = FakeR2()
        settings = {"run_id": RUN_ID, "pod_id": "invented-pod", "shards": {"scope": SCOPE, "urls": shard_urls()}}
        shards = worker.Shards(self.root, settings, self.r2, sleep=lambda _: None)
        for text in ("first", "second"):
            (self.root / "out" / worker.SHARDS / f"{text}.tar").write_bytes(tar_bytes(text))
        shards.finish()
        self.store = object.__new__(r2_archive.ShardStore)
        self.store.scope = dict(SCOPE)
        self.store.client = FakeClient(self.r2.objects)

    def test_read_back_checks_the_manifest_and_every_shard(self):
        manifest = self.store.read_back(RUN_ID, "invented-pod", self.root / "copy.json")
        self.assertEqual(manifest["count"], 2)
        self.assertEqual(json.loads((self.root / "copy.json").read_text()), manifest)

    def test_read_back_refuses_another_run_or_a_changed_shard(self):
        with self.assertRaisesRegex(ValueError, "reserved run"):
            self.store.read_back(RUN_ID, "another-pod", self.root / "copy.json")
        key = f"{SCOPE['prefix']}{RUN_ID}/shard-00001.tar"
        self.r2.objects[key] = tar_bytes("changed")
        with self.assertRaisesRegex(ValueError, "differs from the manifest"):
            self.store.read_back(RUN_ID, "invented-pod", self.root / "copy.json")
        self.assertFalse((self.root / "copy.json").exists())

    def test_write_prefix_is_a_bucket_and_lowercase_parts(self):
        self.assertEqual(r2_archive.write_prefix("heocr-train-private/invented-render/v1/"),
                         ("heocr-train-private", "invented-render/v1/"))
        for bad in ("heocr-train-private/invented", "heocr-train-private/../x/", "Heocr/x/", "heocr-train-private//",
                    "heocr-train-private/a/b/c/d/e/", None):
            with self.assertRaises(ValueError):
                r2_archive.write_prefix(bad)

    def test_another_bucket_needs_its_own_scoped_credential(self):
        with self.assertRaisesRegex(ValueError, "bucket-scoped --r2-write-credentials"):
            r2_archive.ShardStore("1" * 32, "invented-other-bucket/render/", 4)
        with self.assertRaisesRegex(ValueError, "between 1 and 1024"):
            r2_archive.ShardStore("1" * 32, "heocr-train-private/render/", 1025)


if __name__ == "__main__":
    unittest.main()
