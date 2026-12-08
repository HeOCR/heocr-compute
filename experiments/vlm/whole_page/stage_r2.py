"""Create or verify an exact VLM archive in the private TRAIN bucket."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from botocore.exceptions import ClientError
from heocr_compute.remote.r2_output import LocalR2

from data import digest


def stage(path, account, target):
    sha256, size = digest(path), path.stat().st_size
    if not 0 < size <= 5 << 30:
        raise ValueError("expected an archive within the single-PUT size limit")
    key = f"vlm-whole-page/sha256/{sha256}/{path.name}"
    store = LocalR2(account)
    client = store.client
    address = {"Bucket": store.bucket, "Key": key}
    try:
        client.head_object(**address)
    except ClientError as error:
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 404:
            raise ValueError("TRAIN object lookup failed") from None
        try:
            with path.open("rb") as stream:
                client.put_object(**address, Body=stream, ContentLength=size, IfNoneMatch="*",
                                  Metadata={"sha256": sha256})
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise ValueError("TRAIN object upload failed") from None
    response = client.get_object(**address)
    readback = hashlib.sha256()
    with response["Body"] as stream:
        while block := stream.read(4 << 20):
            readback.update(block)
    if response["ContentLength"] != size or readback.hexdigest() != sha256:
        raise ValueError("TRAIN object readback differs from staged bytes")
    return {"transport": "r2", "account": account, "path": key, "target": target, "size": size, "sha256": sha256}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--account", required=True)
    parser.add_argument("--target", choices=("base.tar", "train.tar"), required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.archive, args.account, args.target), sort_keys=True))
