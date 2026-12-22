"""Sign only the two run-scoped R2 objects and verify their collected bytes."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import tempfile

from . import hf_job
from . import r2_input
from .r2_archive_worker import (ARCHIVE, MAX_ARCHIVE, MAX_RECEIPT, MAX_SHARD, MAX_SHARD_MANIFEST, MAX_SHARDS,
                                OPERATIONS, PREFIX, PUT_HEADERS, RECEIPT, SCHEMA, SHARD_MANIFEST, SHARD_OPERATIONS,
                                SHARD_SCHEMA, archive_size, object_key, shard_key, shard_names, sha_file,
                                verify_shard_urls, verify_urls)


# The count is only a sanity bound on a hand-written file. What keeps a pod's inputs safe is every per-pin check
# below (one account, exact key, size and SHA-256, denylist) and the byte total against --max-upload-gb.
MAX_TRAIN_PINS = 800
MAX_TRAIN_PIN_FILE = 512 * 1024  # 800 pins of about 350 bytes (about 280 KB) fit with room


def train_inputs(path, policy, *, max_bytes):
    """Accept only exact R2 tar pins that also pass the local denylist."""
    with path.open("rb") as stream:
        raw = stream.read(MAX_TRAIN_PIN_FILE + 1)
    if len(raw) > MAX_TRAIN_PIN_FILE:
        raise ValueError("R2 TRAIN pin list exceeds 512 KiB")
    pins = json.loads(raw)
    if not isinstance(pins, list) or not 1 <= len(pins) <= MAX_TRAIN_PINS:
        raise ValueError("expected one to 800 R2 TRAIN archive pins")
    targets = set()
    for pin in pins:
        if not isinstance(pin, dict) or set(pin) != {"transport", "account", "path", "target", "size", "sha256"}:
            raise ValueError("R2 TRAIN pins require exact account, key, target, size and SHA-256")
        if (pin["transport"] != "r2" or not hf_job.matches(hf_job.R2_ACCOUNT, pin["account"])
                or not hf_job.matches(hf_job.SHA, pin["sha256"]) or not hf_job.size_ok(pin["size"])):
            raise ValueError("invalid R2 TRAIN pin")
        name = pin["target"]
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.tar", name)
                or not hf_job.safe_path(pin["path"]).endswith(".tar") or name in targets):
            raise ValueError("invalid or repeated R2 TRAIN archive name")
        if policy.deny_reason(pin["path"]):
            raise ValueError("R2 TRAIN object key matches the local denylist")
        policy.check_hash(pin["path"], pin["sha256"])
        targets.add(name)
    if len({pin["account"] for pin in pins}) != 1 or sum(pin["size"] for pin in pins) > max_bytes:
        raise ValueError("R2 TRAIN inputs must share an account and fit the input cap")
    return pins


def train_input_urls(pins, *, lifetime, now):
    from .r2_output import LocalR2

    if not pins:
        return {}
    store = LocalR2(pins[0]["account"])
    try:
        urls = {pin["target"]: store.client.generate_presigned_url(
            "get_object", Params={"Bucket": store.bucket, "Key": pin["path"]}, ExpiresIn=lifetime,
        ) for pin in pins}
    except Exception:
        raise ValueError("could not sign the approved R2 TRAIN objects") from None
    return r2_input.read_urls({"inputs": pins}, json.dumps(urls), now=now, min_remaining=lifetime - 60,
                              max_bytes=r2_input.ARCHIVE_URLS_BYTES)


def _credentials(path):
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise ValueError
            config = {}
            for line in stream:
                parts = shlex.split(line, comments=True)
                if parts[:1] == ["export"]:
                    parts = parts[1:]
                if not parts:
                    continue
                if len(parts) != 1 or "=" not in parts[0]:
                    raise ValueError
                key, value = parts[0].split("=", 1)
                if key in config:
                    raise ValueError
                config[key] = value
        endpoint, bucket = config["R2_ENDPOINT"].rstrip("/"), config["R2_BUCKET"]
        identity = re.fullmatch(r"https://([0-9a-f]{32})\.r2\.cloudflarestorage\.com", endpoint)
        key, secret = config["R2_ACCESS_KEY_ID"], config["R2_SECRET_ACCESS_KEY"]
        if not (identity and hf_job.R2_BUCKET.fullmatch(bucket)
                and hf_job.R2_ACCOUNT.fullmatch(key) and hf_job.SHA.fullmatch(secret)):
            raise ValueError
        return endpoint, identity[1], bucket, key, secret
    except (KeyError, OSError, ValueError):
        raise ValueError("expected a mode-600 bucket-scoped R2 credentials file") from None


class ArchiveStore:
    def __init__(self, credentials, max_bytes):
        if type(max_bytes) is not int or not 0 < max_bytes <= MAX_ARCHIVE:
            raise ValueError("R2 archive limit must be at most 2 GiB")
        endpoint, account, bucket, key, secret = _credentials(Path(credentials).expanduser())
        self.scope = {"account": account, "bucket": bucket, "max_bytes": max_bytes}
        try:
            import boto3
            from botocore.config import Config
        except ImportError:
            raise ValueError("install the local R2 client with pip install '.[r2]'") from None
        try:
            self.client = boto3.client(
                "s3", endpoint_url=endpoint, region_name="auto",
                aws_access_key_id=key, aws_secret_access_key=secret,
                config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                              proxies={}, connect_timeout=10, read_timeout=30,
                              request_checksum_calculation="when_required",
                              response_checksum_validation="when_required"),
            )
        except Exception:
            raise ValueError("could not initialize the private archive client") from None

    def urls(self, run_id, lifetime, now):
        if not 0 < lifetime <= 24 * 3600:
            raise ValueError("archive URL lifetime must fit within 24 hours")
        operations = {"PUT": "put_object", "HEAD": "head_object", "GET": "get_object"}
        urls = {}
        try:
            for name in (ARCHIVE, RECEIPT):
                args = {"Bucket": self.scope["bucket"], "Key": object_key(run_id, name)}
                urls[name] = {}
                for method in OPERATIONS:
                    params = ({**args, "ContentType": PUT_HEADERS["Content-Type"], "IfNoneMatch": "*"}
                              if method == "PUT" else args)
                    urls[name][method] = self.client.generate_presigned_url(
                        operations[method], Params=params, ExpiresIn=lifetime, HttpMethod=method)
        except Exception:
            raise ValueError("could not sign the approved private archive objects") from None
        verify_urls(self.scope, run_id, urls, now=now, min_remaining=lifetime - 30)
        return urls

    def fetch(self, run_id, name, destination, limit, *, size=None, digest=None, missing_ok=False):
        from botocore.exceptions import ClientError

        try:
            response = self.client.get_object(Bucket=self.scope["bucket"], Key=object_key(run_id, name))
        except ClientError as error:
            if missing_ok and error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise ValueError("could not fetch the private archive object") from None
        except Exception:
            raise ValueError("could not fetch the private archive object") from None
        try:
            checked_size, seen, checksum = response["ContentLength"], 0, hashlib.sha256()
            with response["Body"] as stream:
                if not (type(checked_size) is int and 0 < checked_size <= limit
                        and (size is None or size == checked_size)):
                    raise ValueError
                with destination.open("xb") as output:
                    while chunk := stream.read(1024 * 1024):
                        seen += len(chunk)
                        if seen > checked_size:
                            raise ValueError
                        checksum.update(chunk)
                        output.write(chunk)
            if seen != checked_size or (digest is not None and checksum.hexdigest() != digest):
                raise ValueError
        except Exception:
            raise ValueError("private archive length or SHA-256 could not be verified") from None
        return True


def write_prefix(text):
    """Split ``bucket/prefix/`` (as in ``heocr-train-private/invented-render/``) into its bucket and key prefix."""
    bucket, _, prefix = (text or "").partition("/")
    if not hf_job.matches(hf_job.R2_BUCKET, bucket) or not PREFIX.fullmatch(prefix):
        raise ValueError("--r2-write-prefix must be BUCKET/PREFIX/ with up to four lowercase path parts")
    return bucket, prefix


def _client(endpoint, key, secret):
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise ValueError("install the local R2 client with pip install '.[r2]'") from None
    try:
        return boto3.client(
            "s3", endpoint_url=endpoint, region_name="auto", aws_access_key_id=key, aws_secret_access_key=secret,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}, proxies={},
                          connect_timeout=10, read_timeout=30, request_checksum_calculation="when_required",
                          response_checksum_validation="when_required"))
    except Exception:
        raise ValueError("could not initialize the private shard client") from None


class ShardStore:
    """Sign create-only PUT and HEAD URLs for one run's shard keys under a write prefix, and read them back.

    The signing credential stays on this machine: a mode-600 bucket-scoped file (``--r2-write-credentials``), or for
    heocr-train-private the existing local Cloudflare token that already signs training outputs there."""

    def __init__(self, account, write, max_shards, credentials=None):
        bucket, prefix = write_prefix(write)
        if type(max_shards) is not int or not 1 <= max_shards <= MAX_SHARDS:
            raise ValueError("--r2-max-shards must be between 1 and 1024")
        if credentials is not None:
            endpoint, owner, scoped, key, secret = _credentials(Path(credentials).expanduser())
            if owner != account or scoped != bucket:
                raise ValueError("the write credential file is for another account or bucket")
            self.client = _client(endpoint, key, secret)
        elif bucket == r2_input.BUCKET:
            from .r2_output import LocalR2

            self.client = LocalR2(account).client
        else:
            raise ValueError(f"writing to {bucket} needs a bucket-scoped --r2-write-credentials file")
        self.scope = {"account": account, "bucket": bucket, "prefix": prefix, "max_shards": max_shards}

    def urls(self, run_id, lifetime, now):
        if not 0 < lifetime <= 24 * 3600:
            raise ValueError("shard URL lifetime must fit within 24 hours")
        operations = {"PUT": "put_object", "HEAD": "head_object"}
        urls = {}
        try:
            for name in shard_names(self.scope):
                args = {"Bucket": self.scope["bucket"], "Key": shard_key(self.scope, run_id, name)}
                urls[name] = {}
                for method in SHARD_OPERATIONS:
                    params = ({**args, "ContentType": PUT_HEADERS["Content-Type"], "IfNoneMatch": "*"}
                              if method == "PUT" else args)
                    urls[name][method] = self.client.generate_presigned_url(
                        operations[method], Params=params, ExpiresIn=lifetime, HttpMethod=method)
        except Exception:
            raise ValueError("could not sign the approved shard objects") from None
        verify_shard_urls(self.scope, run_id, urls, now=now, min_remaining=lifetime - 30)
        return urls

    def read_back(self, run_id, pod_id, destination, *, opened=None, deadline=None):
        """Fetch the run's shard manifest, check it, and confirm every shard by HEAD (length and MD5 ETag)."""
        try:
            response = self.client.get_object(Bucket=self.scope["bucket"], Key=shard_key(self.scope, run_id, SHARD_MANIFEST))
            with response["Body"] as stream:
                raw = stream.read(MAX_SHARD_MANIFEST + 1)
        except Exception:
            raise ValueError("could not read the shard manifest") from None
        try:
            manifest = json.loads(raw)
            finished = dt.datetime.fromisoformat(manifest["finished_utc"])
            shards = manifest["shards"]
            keys = [shard_key(self.scope, run_id, f"shard-{i:05d}.tar") for i in range(len(shards))]
            if not (len(raw) <= MAX_SHARD_MANIFEST and finished.tzinfo is not None
                    and (opened is None or dt.datetime.fromisoformat(opened) <= finished)
                    and (deadline is None or finished <= dt.datetime.fromisoformat(deadline))
                    and manifest["schema"] == SHARD_SCHEMA and manifest["status"] == "ok"
                    and manifest["run_id"] == run_id and manifest["pod_id"] == pod_id
                    and manifest["account"] == self.scope["account"] and manifest["bucket"] == self.scope["bucket"]
                    and manifest["prefix"] == self.scope["prefix"]
                    and isinstance(shards, list) and 1 <= len(shards) <= self.scope["max_shards"]
                    and manifest["count"] == len(shards)
                    and all(isinstance(r, dict) and r.keys() == {"source", "key", "size", "sha256", "md5"}
                            and r["key"] == key and type(r["size"]) is int and 0 < r["size"] <= MAX_SHARD
                            and hf_job.matches(hf_job.SHA, r["sha256"]) and re.fullmatch(r"[0-9a-f]{32}", r["md5"])
                            for r, key in zip(shards, keys))
                    and manifest["bytes"] == sum(r["size"] for r in shards)):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            raise ValueError("shard manifest does not match the reserved run") from None
        for record in shards:
            try:
                head = self.client.head_object(Bucket=self.scope["bucket"], Key=record["key"])
                found = head["ContentLength"], head["ETag"].strip('"')
            except Exception:
                found = None
            if found != (record["size"], record["md5"]):
                raise ValueError(f"shard {record['key']} is missing or differs from the manifest")
        destination.write_bytes(raw)
        return manifest


def validated_receipt(path, run_id, pod_id, max_bytes, *, opened=None, deadline=None):
    raw = path.read_bytes()
    try:
        receipt = json.loads(raw)
        if not isinstance(receipt, dict) or receipt.keys() != {
            "schema", "run_id", "pod_id", "archive", "size", "sha256", "status", "finished_utc"
        }:
            raise ValueError
        finished = dt.datetime.fromisoformat(receipt["finished_utc"])
        if not (finished.tzinfo is not None and len(raw) <= MAX_RECEIPT
                and (opened is None or dt.datetime.fromisoformat(opened) <= finished)
                and (deadline is None or finished <= dt.datetime.fromisoformat(deadline))
                and receipt["schema"] == SCHEMA and receipt["status"] == "ok"
                and receipt["run_id"] == run_id and receipt["pod_id"] == pod_id
                and receipt["archive"] == ARCHIVE and type(receipt["size"]) is int
                and 0 < receipt["size"] <= max_bytes and hf_job.matches(hf_job.SHA, receipt["sha256"])):
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise ValueError("private archive receipt does not match the reserved run") from None
    return receipt


def collect(api, ledger, run_id, credentials, output, *, out=print, write_credentials=None):
    from .hf_train import settle_collection

    object_key(run_id, ARCHIVE)
    run = ledger.runs().get(run_id, {})
    reserve = run.get("reserve", {})
    scope, pod_id = reserve.get("r2_archive"), run.get("pod", {}).get("pod_id")
    if not scope or not pod_id or reserve.get("account") != ledger.account:
        raise ValueError("no known private archive reservation for this account")
    pod = api.get_pod(pod_id)
    if pod is not None and (pod.get("id") != pod_id or pod.get("status") != "TERMINATED"):
        raise ValueError("collect the private archive after the exact pod is gone")
    store = ArchiveStore(credentials, scope["max_bytes"])
    if store.scope != scope:
        raise ValueError("R2 credential file differs from the reserved archive destination")
    shard_scope, shard_store = reserve.get("r2_shards"), None
    if shard_scope:
        shard_store = ShardStore(shard_scope["account"], shard_scope["bucket"] + "/" + shard_scope["prefix"],
                                 shard_scope["max_shards"], write_credentials)
    names = {ARCHIVE, RECEIPT} | ({SHARD_MANIFEST} if shard_store else set())

    output.mkdir(parents=True, exist_ok=True)
    dest = output / run_id
    with tempfile.TemporaryDirectory(prefix=".archive-collect-", dir=output) as temp:
        pending = Path(temp) / "verified"
        pending.mkdir()
        receipt_path = pending / RECEIPT
        if not store.fetch(run_id, RECEIPT, receipt_path, MAX_RECEIPT, missing_ok=True):
            settle_collection(api, ledger, run_id, run, pod_id, None, None)
            out("The pod is gone and no verified archive receipt was found.")
            return 1
        receipt = validated_receipt(receipt_path, run_id, pod_id, scope["max_bytes"],
                                    opened=reserve["date"], deadline=reserve["deadman_utc"])
        if shutil.disk_usage(pending).free < receipt["size"] + (1 << 30):
            raise ValueError("not enough local disk to collect the verified archive")
        archive = pending / ARCHIVE
        store.fetch(run_id, ARCHIVE, archive, scope["max_bytes"], size=receipt["size"], digest=receipt["sha256"])
        archive_size(archive, scope["max_bytes"])
        shards = shard_store and shard_store.read_back(run_id, pod_id, pending / SHARD_MANIFEST,
                                                       opened=reserve["date"], deadline=reserve["deadman_utc"])
        if dest.exists() or dest.is_symlink():
            if (dest.is_symlink() or not dest.is_dir() or {p.name for p in dest.iterdir()} != names
                    or any((dest / name).is_symlink() or not (dest / name).is_file()
                           or sha_file(dest / name) != sha_file(pending / name) for name in names)):
                raise ValueError("local archive destination holds different data")
        else:
            pending.rename(dest)
    settle_collection(api, ledger, run_id, run, pod_id, object_key(run_id, RECEIPT), receipt)
    out(f"Collected the verified archive and SHA-256 manifest into {dest}.")
    if shards:
        out(f"Shards: {shards['count']} objects, {shards['bytes']} bytes under "
            f"{shards['bucket']}/{shards['prefix']}{run_id}/, each confirmed by length and MD5; "
            f"SHA-256 manifest in {dest / SHARD_MANIFEST}.")
    return 0
