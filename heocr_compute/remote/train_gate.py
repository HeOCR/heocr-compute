"""No training run starts on a list the TRAIN registry's checker does not call CLEAN, or from banned weights.

The launcher (``run --purpose train``, ``hf-train``) and ``train-local`` all go through ``check``:

1. The registry (checker and its tables) is fetched fresh from the main branch of the repository named in
   ``~/.config/heocr/train_registry.toml`` (never committed; keys ``repository``, ``path`` for the lists and ``start_path`` for the banned weights).
2. The training lists are the exact bytes the job gets: for a pod, the R2 pin is downloaded and its size and SHA-256
   checked. Lists that travel beside the recipe are checked too.
3. The checker must exit 0 **and** end with ``RESULT: CLEAN``. A hit, a row it cannot check, a missing registry, a
   failed download, a timeout: each one refuses the run.
4. The starting weights: the banned-weights checker reads the recipe, the lists and every pin's SHA-256 here. The pod
   runs it again over all its verified inputs, inside archives too, before the recipe starts (r2_archive_worker.py).

No flag or variable skips this. An exception is an entry in the registry itself, made by its owners.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib

from . import r2_input
from .policy import Refused

REGISTRY_FILE = "~/.config/heocr/train_registry.toml"
CHECKER = "check_train.py"
CLEAN = "RESULT: CLEAN"
START_CHECKER = "check_start.py"
START_FILES = (START_CHECKER, "BANNED_WEIGHTS.tsv")
KINDS = ("handwriting", "other")
MAX_LIST_OBJECT = 2 << 30        # keep the list in its own small archive, not inside a shard of images
CHECK_TIMEOUT = 15 * 60
ROW_SUFFIXES = (".jsonl", ".tsv", ".csv")
SCRIPT_SUFFIXES = (".py", ".sh", ".bash", ".zsh")
TRAINING_CODE = re.compile(r"\.backward\(|\boptimi[sz]er\.step\(|\blstmtraining\b|\bsegtrain\b|\bketos\b(?:[^\n]|\\\n)*?\strain\b"
                           r"|\bfinetune_\w+|\btrain(?:_\w+)?\.py\b")


def _sha(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# -- the registry --------------------------------------------------------------------------------------
def _gh(path, *, raw=False) -> bytes:
    command = ["gh", "api", path] + (["-H", "Accept: application/vnd.github.raw"] if raw else [])
    result = subprocess.run(command, capture_output=True, timeout=120)
    if result.returncode or not result.stdout:
        raise OSError("gh api failed")
    return result.stdout


def fetch_registry(destination: Path) -> str:
    """Download both registry folders at their current main commit; return the commit.

    The list registry goes to ``destination``, the banned-weights one to ``destination/start``."""
    config = Path(REGISTRY_FILE).expanduser()
    try:
        settings = tomllib.loads(config.read_text(encoding="utf-8"))
        repository = settings["repository"]
        folders = {settings["path"]: destination, settings["start_path"]: destination / "start"}
        if not (re.fullmatch(r"[\w.-]+/[\w.-]+", repository) and len(folders) == 2
                and all(re.fullmatch(r"[\w./-]+", folder) for folder in folders)):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise Refused(f"no usable TRAIN registry configured ({config}): no training run may start") from None
    try:
        commit = json.loads(_gh(f"repos/{repository}/commits/main"))["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError
        for folder, target in folders.items():
            target.mkdir(exist_ok=True)
            for entry in json.loads(_gh(f"repos/{repository}/contents/{folder}?ref={commit}")):
                name = entry["name"]
                if entry["type"] != "file" or name.endswith(".md"):
                    continue
                if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", name):
                    raise ValueError
                data = _gh(f"repos/{repository}/contents/{folder}/{name}?ref={commit}", raw=True)
                if len(data) != entry["size"]:
                    raise ValueError
                (target / name).write_bytes(data)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        raise Refused("could not fetch the current TRAIN registry: no training run may start") from None
    if not all(p.is_file() for p in (destination / CHECKER, *(destination / "start" / n for n in START_FILES))):
        raise Refused("the TRAIN registry has no checker: no training run may start")
    return commit


# -- the lists -----------------------------------------------------------------------------------------
def pinned_list(name, pins, sign, destination: Path) -> Path:
    """The exact bytes of ``TARGET`` or ``TARGET.tar:MEMBER`` from its R2 pin."""
    target, _, member = name.partition(":")
    pin = next((p for p in pins if p["target"] == target and p.get("transport") == "r2"), None)
    if pin is None:
        raise Refused(f"training list {name}: {target} is not one of this run's R2 pins")
    if target.endswith(".tar") != bool(member):
        raise Refused(f"training list {name}: name a list inside a .tar as TARGET.tar:MEMBER")
    if pin["size"] > MAX_LIST_OBJECT:
        raise Refused(f"training list {name}: pin the list in its own archive, at most 2 GiB")
    whole = destination / "object"
    try:
        r2_input.download(pin, sign(pin), whole)
    except (OSError, ValueError):
        raise Refused(f"training list {name}: could not download and verify it from R2") from None
    if not member:
        return whole.rename(destination / PurePosixPath(target).name)
    wanted = PurePosixPath(member)
    try:
        with tarfile.open(whole, "r:") as archive:
            found = [m for m in archive if PurePosixPath(m.name) == wanted]
            if len(found) != 1 or not found[0].isfile():      # a repeated name would extract to other bytes
                raise ValueError
            path = destination / wanted.name
            with archive.extractfile(found[0]) as source, path.open("xb") as output:
                shutil.copyfileobj(source, output)
    except (OSError, ValueError, tarfile.TarError):
        raise Refused(f"training list {name}: not exactly one regular file of that name in the archive") from None
    whole.unlink()
    return path


def is_row_list(path: Path) -> bool:
    """A file of data rows: JSONL, TSV, CSV, or JSON holding a list of objects."""
    if path.suffix.lower() in ROW_SUFFIXES:
        return True
    if path.suffix.lower() != ".json":
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True                                            # unreadable: let the checker refuse it
    groups = [data] if isinstance(data, list) else list(data.values()) if isinstance(data, dict) else []
    return any(isinstance(g, list) and g and all(isinstance(x, dict) for x in g) for g in groups)


def _code(command: str, files) -> str:
    texts = [command]
    for path in files:
        if Path(path).suffix.lower() in SCRIPT_SUFFIXES:
            texts.append(Path(path).read_text(encoding="utf-8", errors="replace"))
    return "\n".join(texts)


def refuse_hidden_training(command: str, files) -> None:
    """A run declared as something else may not carry training code."""
    found = TRAINING_CODE.search(_code(command, files))
    if found:
        raise Refused(f"this run is declared --purpose other but its recipe has training code ({found[0]!r}); "
                      "use --purpose train with --train-list")


def require_mention(names, command: str, files) -> None:
    code = _code(command, files)
    for name in names:
        if PurePosixPath(name.partition(":")[2] or name).name not in code:
            raise Refused(f"training list {name}: the recipe never names it, so it is not the list the job reads")


# -- the check -----------------------------------------------------------------------------------------
def run_checker(registry: Path, files, *, nc: bool, handwriting: bool, out=print) -> None:
    command = [sys.executable, "-I", str(registry / CHECKER), "--registry", str(registry), "--require-ids"]
    try:
        flags = (["--nc"] if nc else []) + (["--handwriting"] if handwriting else [])
        result = subprocess.run([*command, *flags, *map(str, files)], capture_output=True, text=True,
                                timeout=CHECK_TIMEOUT)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Refused("the TRAIN checker could not run: no training run may start") from None
    lines = result.stdout.strip().splitlines()                 # aggregate counts only, by the checker's contract
    for line in lines:
        out(f"  {line}")
    if result.returncode != 0 or not lines or lines[-1].strip() != CLEAN:
        raise Refused(f"the TRAIN checker did not pass this list (exit {result.returncode}): no training run may start. "
                      "There is no override; an exception is an entry in the registry")


def run_start_checker(registry: Path, items, *, out=print) -> None:
    try:
        result = subprocess.run([sys.executable, "-I", str(registry / "start" / START_CHECKER), *map(str, items)],
                                capture_output=True, text=True, timeout=CHECK_TIMEOUT)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Refused("the starting-weights checker could not run: no training run may start") from None
    lines = result.stdout.strip().splitlines()
    for line in lines[-20:]:
        out(f"  start weights: {line}")
    if result.returncode != 0 or not lines or not lines[-1].startswith("OK "):
        raise Refused(f"the starting-weights checker did not pass this run (exit {result.returncode}): "
                      "no training run may start. There is no override")


def check(*, lists=(), pins=(), sign=None, local=(), start=(), nc=False, kind=None, out=print) -> tuple[dict, dict]:
    """Refuse, or return the record of a passed check and the starting-weights checker's files for the pod.

    ``lists`` are R2 names, ``local`` are lists on this machine, ``start`` is what may name or hold starting weights."""
    if not lists and not local:
        raise Refused("a training run must name its list (--train-list)")
    if kind not in KINDS:
        raise Refused("say what the lists hold: --train-kind handwriting (also router and segmenter lists) or other")
    with tempfile.TemporaryDirectory(prefix="heocr-train-check-") as temp:
        registry = Path(temp) / "registry"
        registry.mkdir()
        files, record = [], []
        for number, name in enumerate(lists):
            folder = Path(temp) / f"list-{number}"
            folder.mkdir()
            files.append(pinned_list(name, pins, sign, folder))
            record.append({"list": name, "sha256": _sha(files[-1])})
        for path in local:
            files.append(Path(path))
            record.append({"list": Path(path).name, "sha256": _sha(path)})
        commit = fetch_registry(registry)
        out(f"TRAIN check: {len(files)} lists against registry {commit[:12]}")
        run_checker(registry, files, nc=nc, handwriting=kind == "handwriting", out=out)
        run_start_checker(registry, [*start, *files, *(p["sha256"] for p in pins)], out=out)
        if [_sha(f) for f in files] != [r["sha256"] for r in record]:
            raise Refused("a training list changed while it was being checked")
        bundle = {name: (registry / "start" / name).read_text(encoding="utf-8") for name in START_FILES}
    return {"registry_commit": commit, "result": "CLEAN", "nc": nc, "kind": kind, "lists": record}, bundle


def train_local(lists, command, *, nc=False, kind=None, state: Path, out=print) -> int:
    """Check local lists, then run the training command on this machine."""
    command = command[1:] if command[:1] == ["--"] else command
    if not lists or not command:
        raise Refused("train-local needs --train-list FILE and, after --, the training command")
    lists = [Path(p).expanduser() for p in lists]
    named = [p for p in map(Path, command) if p.is_file()]
    extra = [p for p in named if is_row_list(p) and p.resolve() not in {x.resolve() for x in lists}]
    for path in lists:
        if not path.is_file():
            raise Refused(f"training list {path}: not a file")
    require_mention([p.name for p in lists], " ".join(command), named)
    record, _ = check(local=[*lists, *extra], start=named, nc=nc, kind=kind, out=out)
    with (state / "train-local.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"command": command, "train_check": record}) + "\n")
    sys.stdout.flush()
    return subprocess.call(command, env={**os.environ, "HEOCR_TRAIN_CHECKED": record["registry_commit"]})
