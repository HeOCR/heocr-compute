"""Unpack a verified base or TRAIN tar with an exact regular-file contract."""
import argparse
from pathlib import Path, PurePosixPath
import re
import tarfile

BASE_FILES = frozenset({"chat_template.json", "config.json", "generation_config.json", "merges.txt",
                        "model.safetensors", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                        "video_preprocessor_config.json", "vocab.json"})
GRANITE_BASE_FILES = frozenset({"chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
                               "processor_config.json", "tokenizer.json", "tokenizer_config.json"})
TRAIN_REQUIRED = frozenset({"dataset.json", "train.jsonl"})
TRAIN_PAGE = re.compile(r"pages/[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png\Z")


def unpack(archive, output, mode):
    output.mkdir(exist_ok=False)
    names = set()
    base_files = {"base": BASE_FILES, "granite-base": GRANITE_BASE_FILES}.get(mode)
    # Granite's checkpoint and processor exceed the single-PUT cap as an uncompressed tar.
    archive_mode = "r|gz" if mode == "granite-base" else "r:"
    with tarfile.open(archive, mode=archive_mode) as stream:
        for member in stream:
            name = member.name
            expected = name in base_files if base_files else name in TRAIN_REQUIRED or TRAIN_PAGE.fullmatch(name)
            if not expected or not member.isfile() or name in names or PurePosixPath(name).as_posix() != name:
                raise ValueError("archive has an unexpected member")
            names.add(name)
            stream.extract(member, output, filter="data")
    if base_files and names != base_files:
        raise ValueError("base archive has missing files")
    if mode == "train" and not (TRAIN_REQUIRED < names):
        raise ValueError("TRAIN archive has missing data or metadata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("base", "granite-base", "train"))
    args = parser.parse_args()
    unpack(args.archive, args.output, args.mode)
