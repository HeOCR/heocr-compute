"""Pod-local supervisor for one private, verified tar return."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

from . import r2_input

ARCHIVE = "output.tar"
RECEIPT = "manifest.json"
SCHEMA = "heocr_r2_archive.v1"
MAX_ARCHIVE = 2 << 30
MAX_RECEIPT = 8192
RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
PUT_HEADERS = {"Content-Type": "application/octet-stream", "If-None-Match": "*"}
PUT_SIGNED = "content-type;host;if-none-match"
OPERATIONS = ("PUT", "HEAD", "GET")
SETTINGS_LIMIT = 4 << 20

# Opt-in sharded return (--r2-write-prefix). The job moves each finished tar into out/shards/ (an atomic rename);
# the supervisor uploads it to <prefix><run_id>/shard-NNNNN.tar through a create-only presigned PUT, checks it by
# HEAD (length and MD5 ETag), deletes the local copy, and at the end publishes a SHA-256 manifest. The pod holds
# presigned URLs for exactly these keys and no credential.
SHARDS = "shards"
SHARD_MANIFEST = "shards.json"
SHARD_SCHEMA = "heocr_r2_shards.v1"
MAX_SHARD = 4 << 30          # below R2's 5 GB single-PUT limit
MAX_SHARDS = 1024
MAX_SHARD_MANIFEST = 1 << 20
SHARD_OPERATIONS = ("PUT", "HEAD")
SHARD_POLL = 10
PUT_ATTEMPTS = 4
PREFIX = re.compile(r"(?:[a-z0-9][a-z0-9._-]{0,62}/){1,4}")
SHARD_SOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.tar")
SHARD_OBJECT = re.compile(r"shard-\d{5}\.tar")


def object_key(run_id, name):
    if not RUN_ID.fullmatch(run_id) or name not in (ARCHIVE, RECEIPT):
        raise ValueError("invalid archive run or object name")
    return f"runs/{run_id}/{name}"


def verify_urls(scope, run_id, urls, *, now=None, min_remaining=0):
    if not isinstance(urls, dict) or urls.keys() != {ARCHIVE, RECEIPT}:
        raise ValueError("archive secrets must identify exactly two output objects")
    now = now or dt.datetime.now(dt.timezone.utc)
    for name, methods in urls.items():
        if not isinstance(methods, dict) or methods.keys() != set(OPERATIONS):
            raise ValueError("archive secrets must include PUT, HEAD and GET")
        for method, url in methods.items():
            r2_input.check_url({"account": scope["account"], "path": object_key(run_id, name)}, url,
                               now=now, min_remaining=min_remaining, bucket=scope["bucket"], method=method,
                               signed_headers=PUT_SIGNED if method == "PUT" else "host")


def shard_key(scope, run_id, name):
    if (not RUN_ID.fullmatch(run_id) or not PREFIX.fullmatch(scope["prefix"])
            or not (name == SHARD_MANIFEST or SHARD_OBJECT.fullmatch(name))):
        raise ValueError("invalid shard run, prefix or object name")
    return f"{scope['prefix']}{run_id}/{name}"


def shard_names(scope):
    count = scope["max_shards"]
    if type(count) is not int or not 1 <= count <= MAX_SHARDS:
        raise ValueError("shard count must be between 1 and 1024")
    return [f"shard-{i:05d}.tar" for i in range(count)] + [SHARD_MANIFEST]


def verify_shard_urls(scope, run_id, urls, *, now=None, min_remaining=0):
    if (not isinstance(scope, dict) or scope.keys() != {"account", "bucket", "prefix", "max_shards"}
            or not isinstance(urls, dict) or urls.keys() != set(shard_names(scope))):
        raise ValueError("shard secrets must identify exactly the signed shard objects")
    now = now or dt.datetime.now(dt.timezone.utc)
    for name, methods in urls.items():
        if not isinstance(methods, dict) or methods.keys() != set(SHARD_OPERATIONS):
            raise ValueError("shard secrets must include PUT and HEAD")
        for method, url in methods.items():
            r2_input.check_url({"account": scope["account"], "path": shard_key(scope, run_id, name)}, url,
                               now=now, min_remaining=min_remaining, bucket=scope["bucket"], method=method,
                               signed_headers=PUT_SIGNED if method == "PUT" else "host")


def archive_size(path, limit):
    if not 0 < limit <= MAX_ARCHIVE:
        raise ValueError("archive is empty or exceeds the bounded size")
    return tar_size(path, limit)


def tar_size(path, limit):
    if path.is_symlink() or not path.is_file():
        raise ValueError("output must be a regular tar file")
    size = path.stat().st_size
    if not 0 < size <= limit:
        raise ValueError("archive is empty or exceeds the bounded size")
    seen, files = set(), 0
    try:
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (name.is_absolute() or ".." in name.parts or name in seen
                        or not (member.isfile() or member.isdir())):
                    raise ValueError("archive contains an unsafe or repeated member")
                seen.add(name)
                files += member.isfile()
    except tarfile.TarError:
        raise ValueError("output must be an uncompressed tar") from None
    if not files:
        raise ValueError("archive must contain at least one regular file")
    return size


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _call(opener, method, url, *, data=None, size=None):
    try:
        headers = {**PUT_HEADERS, "Content-Length": str(size)} if method == "PUT" else {}
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        return opener.open(request, timeout=30)
    except urllib.error.HTTPError as error:
        error.close()
        raise ValueError(f"private archive {method} failed") from None
    except (OSError, ValueError):
        raise ValueError(f"private archive {method} failed") from None


def upload_and_verify(opener, methods, data, size, expected):
    with _call(opener, "PUT", methods["PUT"], data=data, size=size) as response:
        if response.status != 200:
            raise ValueError("private archive PUT was unconfirmed")
    with _call(opener, "HEAD", methods["HEAD"]) as response:
        if response.status != 200 or response.headers.get("Content-Length") != str(size):
            raise ValueError("private archive HEAD size differs")
    digest, seen = hashlib.sha256(), 0
    with _call(opener, "GET", methods["GET"]) as response:
        if response.status != 200 or response.headers.get("Content-Length") != str(size):
            raise ValueError("private archive GET size differs")
        while chunk := response.read(1024 * 1024):
            seen += len(chunk)
            if seen > size:
                raise ValueError("private archive readback exceeds its size")
            digest.update(chunk)
    if seen != size or digest.hexdigest() != expected:
        raise ValueError("private archive readback SHA-256 differs")


def _head(opener, url):
    """Length and MD5 ETag of an object, or None when it cannot be read."""
    try:
        with _call(opener, "HEAD", url) as response:
            if response.status != 200:
                return None
            return response.headers.get("Content-Length"), (response.headers.get("ETag") or "").strip('"')
    except ValueError:
        return None


def put_verified(opener, methods, source, size, md5, *, sleep=time.sleep):
    """Create one object and confirm it by HEAD. A create-only key that already holds the same length and MD5 is an
    earlier attempt that arrived with its answer lost; a different object there is never overwritten."""
    for attempt in range(PUT_ATTEMPTS):
        if attempt:
            sleep(5 * attempt)
        try:
            if isinstance(source, bytes):
                with _call(opener, "PUT", methods["PUT"], data=source, size=size):
                    pass
            else:
                with source.open("rb") as data, _call(opener, "PUT", methods["PUT"], data=data, size=size):
                    pass
        except ValueError:
            pass
        seen = _head(opener, methods["HEAD"])
        if seen == (str(size), md5):
            return
        if seen is not None:
            raise ValueError("a different object already holds this shard key")
    raise ValueError("shard upload could not be confirmed")


def digests(path):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


class Shards:
    """Upload each finished tar the job moves into out/shards/, then the SHA-256 manifest."""

    def __init__(self, root, settings, opener, *, sleep=time.sleep):
        self.root, self.run_id, self.pod_id = root, settings["run_id"], settings["pod_id"]
        self.scope, self.urls = settings["shards"]["scope"], settings["shards"]["urls"]
        self.opener, self.sleep = opener, sleep
        self.dir = root / "out" / SHARDS
        self.dir.mkdir(mode=0o755, exist_ok=True)
        self.records, self.sources = [], set()

    def drain(self):
        for path in sorted(self.dir.iterdir()):
            if path.name.startswith("."):
                continue                                   # the job's partial files, not yet moved in
            if not SHARD_SOURCE.fullmatch(path.name) or path.name in self.sources:
                raise ValueError("out/shards/ holds an unexpected or repeated name")
            if len(self.records) >= self.scope["max_shards"]:
                raise ValueError("the job wrote more shards than were signed")
            size = tar_size(path, MAX_SHARD)
            sha, md5 = digests(path)
            name = f"shard-{len(self.records):05d}.tar"
            put_verified(self.opener, self.urls[name], path, size, md5, sleep=self.sleep)
            self.records.append({"source": path.name, "key": shard_key(self.scope, self.run_id, name),
                                 "size": size, "sha256": sha, "md5": md5})
            self.sources.add(path.name)
            path.unlink()

    def finish(self):
        self.drain()
        if not self.records:
            raise ValueError("the job wrote no shards")
        manifest = {"schema": SHARD_SCHEMA, "run_id": self.run_id, "pod_id": self.pod_id,
                    "account": self.scope["account"], "bucket": self.scope["bucket"], "prefix": self.scope["prefix"],
                    "count": len(self.records), "bytes": sum(r["size"] for r in self.records),
                    "shards": self.records, "status": "ok",
                    "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        raw = (json.dumps(manifest, sort_keys=True) + "\n").encode()
        if len(raw) > MAX_SHARD_MANIFEST:
            raise ValueError("shard manifest exceeds its limit")
        put_verified(self.opener, self.urls[SHARD_MANIFEST], raw, len(raw),
                     hashlib.md5(raw, usedforsecurity=False).hexdigest(), sleep=self.sleep)
        out = self.root / "out"
        (out / SHARD_MANIFEST).write_bytes(raw)
        archive = out / ARCHIVE
        if not archive.exists() and not archive.is_symlink():
            # The run's own small return: its log and the shard manifest.
            with tarfile.open(archive, "w") as tar:
                for name in ("job.log", SHARD_MANIFEST):
                    if (out / name).is_file():
                        tar.add(out / name, arcname=name)
        return manifest


def run_with_shards(args, shards, **kwargs):
    child = subprocess.Popen(args, **kwargs)
    try:
        while True:
            try:
                child.wait(timeout=SHARD_POLL)
                break
            except subprocess.TimeoutExpired:
                shards.drain()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, args)


def publish(root, settings, opener=None):
    scope, urls = settings["scope"], settings["urls"]
    run_id = settings["run_id"]
    verify_urls(scope, run_id, urls)
    opener = opener or urllib.request.build_opener(r2_input.NoRedirect(), urllib.request.ProxyHandler({}))
    path = root / "out" / ARCHIVE
    size = archive_size(path, scope["max_bytes"])
    sha = sha_file(path)
    with path.open("rb") as data:
        upload_and_verify(opener, urls[ARCHIVE], data, size, sha)
    receipt = {"schema": SCHEMA, "run_id": run_id, "pod_id": settings["pod_id"], "archive": ARCHIVE,
               "size": size, "sha256": sha, "status": "ok",
               "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    raw = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    upload_and_verify(opener, urls[RECEIPT], raw, len(raw), hashlib.sha256(raw).hexdigest())


def check_start(root, settings, log):
    """Before a training recipe starts: none of its inputs, inside archives too, is a banned starting weight."""
    folder = root / "start-check"
    folder.mkdir(mode=0o700)
    for name in ("check_start.py", "BANNED_WEIGHTS.tsv"):
        (folder / name).write_text(settings["start_check"][name], encoding="utf-8")
    items = [str(path) for path in (root / "in", root / "r2-in") if path.is_dir()]
    result = subprocess.run([sys.executable, "-I", str(folder / "check_start.py"), *items,
                             *(pin["sha256"] for pin in settings.get("inputs", []))],
                            stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    log.flush()
    if result.returncode:
        print("Refused: the starting-weights check did not pass. The recipe was not started.", flush=True)
        raise ValueError("starting weights refused")


def supervise(root):
    secret = root / ".archive-secret"
    started = time.monotonic()
    try:
        try:
            with secret.open("rb") as stream:
                raw = stream.read(SETTINGS_LIMIT + 1)
                if len(raw) > SETTINGS_LIMIT:
                    raise ValueError("archive settings exceed 4 MiB")
                settings = json.loads(raw)
        finally:
            secret.unlink(missing_ok=True)
        verify_urls(settings["scope"], settings["run_id"], settings["urls"],
                    min_remaining=settings["seconds"])
        shards = None
        if "shards" in settings:
            verify_shard_urls(settings["shards"]["scope"], settings["run_id"], settings["shards"]["urls"],
                              min_remaining=settings["seconds"])
        # The renderer receives only ordinary runtime configuration.
        allowed = ("PATH", "LANG", "LC_ALL", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                   "NVIDIA_VISIBLE_DEVICES")
        env = {key: os.environ[key] for key in allowed if key in os.environ}
        pins = settings.get("inputs", [])
        urls = r2_input.read_urls({"inputs": pins}, json.dumps(settings.get("input_urls", {})),
                                  min_remaining=settings["seconds"], max_bytes=r2_input.ARCHIVE_URLS_BYTES)
        (root / "archive.ready").touch(exist_ok=False)
        with (root / "out" / "job.log").open("wb") as log:
            if pins:
                inputs = root / "r2-in"
                inputs.mkdir(mode=0o700, exist_ok=False)
                for pin in pins:
                    name = pin["target"]
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.tar", name):
                        raise ValueError("invalid R2 input target")
                    log.write(f"Downloading verified R2 input: {name}\n".encode())
                    log.flush()
                    r2_input.download(pin, urls[name], inputs / name)
                log.write(b"R2 inputs verified. Starting job.\n")
                log.flush()
            if "start_check" in settings:
                check_start(root, settings, log)
            seconds = int(settings["seconds"] - (time.monotonic() - started)) if pins else settings["seconds"]
            if seconds <= 0:
                raise ValueError("R2 inputs consumed the work allowance")
            args = ["timeout", "--kill-after=10", str(seconds), "bash", "-lc", settings["cmd"]]
            if "shards" in settings:
                shards = Shards(root, settings, urllib.request.build_opener(r2_input.NoRedirect(),
                                                                            urllib.request.ProxyHandler({})))
                run_with_shards(args, shards, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            else:
                subprocess.run(args, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
        if shards is not None:
            shards.finish()
        publish(root, settings)
    except Exception:
        # Signed URLs and provider exceptions never reach the job log or console.
        print("Autonomous archive failed before a verified receipt was published.", flush=True)
        return 1
    finally:
        subprocess.run(["sh", str(root / "deadman.sh"), "now"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(supervise(Path("/heocr")))
