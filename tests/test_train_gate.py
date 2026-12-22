"""The training gate, offline: an invented registry, invented writers and a fake R2. No pod, no network."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import test_runner
from heocr_compute.remote import cli, r2_archive, train_gate
from heocr_compute.remote.policy import Refused

LOCKED = "invented-writer-locked"
# Stands in for the registry's checker: same command line, exit codes and last line.
CHECKER = '''import json, sys
registry = sys.argv[sys.argv.index("--registry") + 1]
locked = open(registry + "/locked.tsv").read().split()
assert "--require-ids" in sys.argv
files = [a for a in sys.argv[1:] if a.endswith(".jsonl")]
rows = [json.loads(l) for f in files for l in open(f)]
if any(r.get("writer_id") in locked for r in rows): print("RESULT: HIT"); sys.exit(1)
if not rows or ("--handwriting" in sys.argv and any("writer_id" not in r for r in rows)): print("RESULT: NOT CHECKABLE"); sys.exit(3)
print("RESULT: CLEAN")
'''

BANNED = "b" * 64
START_CHECKER = f'''import pathlib, sys
files = [q for a in sys.argv[1:] for p in [pathlib.Path(a)] for q in (p.rglob("*") if p.is_dir() else [p]) if q.is_file()]
text = " ".join(sys.argv[1:]) + "".join(q.read_text(errors="replace") for q in files)
if "{BANNED}" in text: print("BANNED"); sys.exit(1)
print("OK 1 hashes checked")
'''


def jsonl(*writers):
    return "".join(json.dumps({"id": f"line-{n}", **({"writer_id": w} if w else {})}) + "\n"
                   for n, w in enumerate(writers)).encode()


def tar(*members):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, body in members:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    return data.getvalue()


class GateTest(test_runner.RunnerCase):
    def setUp(self):
        super().setUp()
        self.objects, self.checker, self.start_checker, self.fetched = {}, CHECKER, START_CHECKER, 0
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for target, name, new in ((train_gate, "fetch_registry", self.registry),
                                  (train_gate.r2_input, "download", self.download),
                                  (r2_archive, "train_input_urls", lambda pins, **kw: {p["target"]: "url" for p in pins}),
                                  (r2_archive, "ArchiveStore", lambda *a: SimpleNamespace(
                                      scope={"account": "1" * 32, "bucket": "invented", "max_bytes": 1},
                                      urls=lambda *a: {}))):
            self.stack.enter_context(mock.patch.object(target, name, new))
        (self.inputs / "job.sh").write_text("python3 fit.py r2-in/list.jsonl\n")
        self.pins = Path(self.tmp.name) / "pins.json"

    def registry(self, destination):
        self.fetched += 1
        (destination / train_gate.CHECKER).write_text(self.checker)
        (destination / "locked.tsv").write_text(LOCKED + "\n")
        (destination / "start").mkdir()
        (destination / "start" / "check_start.py").write_text(self.start_checker)
        (destination / "start" / "BANNED_WEIGHTS.tsv").write_text(BANNED + "\n")
        return "a" * 40

    def download(self, pin, url, path):
        body = self.objects[pin["target"]]
        if hashlib.sha256(body).hexdigest() != pin["sha256"]:
            raise ValueError("invented mismatch")
        path.write_bytes(body)

    def pin(self, body):
        self.objects["list.tar"] = body
        self.pins.write_text(json.dumps([{"transport": "r2", "account": "1" * 32, "path": "invented/list.tar",
                                          "target": "list.tar", "size": len(body),
                                          "sha256": hashlib.sha256(body).hexdigest()}]))

    def launch(self, **kw):
        test_runner.manifest.dump(test_runner.manifest.build(self.inputs, self.policy), self.manifest)
        args = dict(purpose="train", train_kind="handwriting", train_lists=("list.tar:list.jsonl",), archive_train_pins=self.pins,
                    archive_credentials=Path("invented"), profile=test_runner.profiles.PROFILES["cpu"], hours=1,
                    run_cap=5, max_pull_gb=1)
        args.update(kw)
        run = self.make(test_runner.FakeRemote({}))
        with mock.patch.object(run, "_execute", side_effect=lambda *a, **k: self.api.create_pod({"name": "invented"})
                               and {"status": "archive_running"}) as execute:
            try:
                return run.run(self.spec(**args))
            finally:
                self.executed, self.execution = execute.call_count, execute.call_args

    def refused(self, text, **kw):
        with self.assertRaisesRegex(Refused, text):
            self.launch(**kw)
        self.assertEqual(self.executed, 0)
        self.assertFalse([e for e in self.ledger.events() if e["event"] == "reserve"])

    def test_a_locked_writer_in_the_pinned_list_stops_the_run_before_any_pod(self):
        self.pin(tar(("list.jsonl", jsonl("invented-writer-1", LOCKED))))
        self.refused("did not pass")
        self.refused("did not pass", dry_run=True)

    def test_a_clean_list_starts_and_the_check_is_in_the_ledger(self):
        body = jsonl("invented-writer-1")
        self.pin(tar(("./list.jsonl", body)))
        self.assertEqual(self.launch()["status"], "archive_running")
        self.assertEqual(self.executed, 1)
        entry, = [e for e in self.ledger.events() if e["event"] == "reserve"]
        self.assertEqual(entry["purpose"], "train")
        self.assertEqual(entry["train_check"], {
            "registry_commit": "a" * 40, "result": "CLEAN", "nc": False, "kind": "handwriting",
            "lists": [{"list": "list.tar:list.jsonl", "sha256": hashlib.sha256(body).hexdigest()}]})

    def test_a_row_without_a_writer_id_stops_the_run(self):
        self.pin(tar(("list.jsonl", jsonl("invented-writer-1", None))))
        self.refused("did not pass")

    def test_a_list_uploaded_beside_the_recipe_is_checked_too(self):
        self.pin(tar(("list.jsonl", jsonl("invented-writer-1"))))
        (self.inputs / "extra.jsonl").write_bytes(jsonl(LOCKED))
        self.refused("did not pass")

    def test_every_way_the_check_cannot_run_is_a_refusal(self):
        self.pin(tar(("list.jsonl", jsonl("invented-writer-1"))))
        for checker in ("raise SystemExit(2)", "", "print('RESULT: NOT CHECKABLE')", "print('RESULT: CLEAN'); raise SystemExit(3)"):
            with self.subTest(checker):
                self.checker = checker
                self.refused("did not pass")
        self.checker = CHECKER
        with mock.patch.object(train_gate.subprocess, "run", side_effect=train_gate.subprocess.TimeoutExpired("x", 1)):
            self.refused("could not run")
        with mock.patch.object(train_gate, "fetch_registry", side_effect=Refused("no usable TRAIN registry")):
            self.refused("no usable")
        self.objects["list.tar"] += b"changed"
        self.refused("could not download")

    def test_the_list_must_be_named_pinned_unique_and_read_by_the_recipe(self):
        body = jsonl("invented-writer-1")
        self.pin(tar(("list.jsonl", body), ("./list.jsonl", jsonl(LOCKED))))
        self.refused("not exactly one")
        self.pin(tar(("list.jsonl", body)))
        self.refused("must name its list", train_lists=())
        self.refused("not one of this run's R2 pins", train_lists=("other.tar:list.jsonl",))
        self.refused("inside a .tar", train_lists=("list.tar",), cmd="read list.tar")
        self.refused("never names it", train_lists=("list.tar:unread.jsonl",))
        self.refused("not one of this run's R2 pins", archive_train_pins=None)

    def test_a_run_must_say_what_it_is_and_other_may_not_hide_training(self):
        self.pin(tar(("list.jsonl", jsonl(LOCKED))))
        self.refused("--purpose train or --purpose other", purpose=None, train_lists=(), train_kind=None)
        self.refused("belong to --purpose train", purpose="other")
        (self.inputs / "fit.py").write_text("loss.backward()\n")
        self.refused("training code", purpose="other", train_lists=(), train_kind=None)
        (self.inputs / "fit.py").write_text("print('invented reading run')\n")
        self.launch(purpose="other", train_lists=(), train_kind=None)
        self.assertEqual((self.executed, self.fetched), (1, 0))

    def test_training_code_is_recognised_with_options_and_line_breaks(self):
        for code in ("ketos -d cuda:0 --workers 8 segtrain -o out", "ketos -d cuda:0 \\\n  train -o out", "lstmtraining --x",
                     "optimizer.step()", "python3 in/train_lines.py", "finetune_reader.run()"):
            with self.subTest(code), self.assertRaisesRegex(Refused, "training code"):
                train_gate.refuse_hidden_training(code, ())
        for code in ("ketos -d cuda:0 segtest -m m", "bash in/render.sh", "ketos test -m m\necho train done"):
            train_gate.refuse_hidden_training(code, ())

    def test_the_kind_of_list_must_be_said_and_only_handwriting_needs_writers(self):
        self.pin(tar(("list.jsonl", jsonl(None))))
        self.refused("--train-kind", train_kind=None)
        self.refused("did not pass", train_kind="handwriting")
        self.launch(train_kind="other")
        self.assertEqual(self.executed, 1)

    def test_banned_starting_weights_stop_the_run_and_the_pod_gets_the_checker(self):
        self.pin(tar(("list.jsonl", jsonl("invented-writer-1"))))
        self.launch()
        self.assertEqual(self.execution.kwargs["archive_return"][-1],
                         {"check_start.py": START_CHECKER, "BANNED_WEIGHTS.tsv": BANNED + "\n"})
        self.ledger.path.unlink()
        (self.inputs / "config.txt").write_text(f"parent {BANNED}\n")
        self.refused("starting-weights checker did not pass")
        (self.inputs / "config.txt").unlink()
        for checker in ("", "raise SystemExit(2)", "print('OK 1'); raise SystemExit(1)"):
            with self.subTest(checker):
                self.start_checker = checker
                self.refused("starting-weights checker did not pass")

    def test_no_flag_or_variable_skips_the_check(self):
        for command in ("run", "hf-train", "train-local"):
            with contextlib.redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit):
                cli.main([command, "--help"])
            for word in ("force", "skip", "override", "no-check", "existing-list"):
                self.assertNotIn(f"--{word}", text.getvalue())
        self.assertNotIn("environ.get", Path(train_gate.__file__).read_text())

    def local(self, *writers, command=None):
        path, mark = self.inputs / "local.jsonl", self.inputs / "started"
        path.write_bytes(jsonl(*writers))
        command = command or [sys.executable, "-c", f"open({str(mark)!r}, 'w')", str(path)]
        with mock.patch.object(cli, "state_dir", lambda: Path(self.tmp.name)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["train-local", "--train-kind", "handwriting", "--train-list", str(path), "--", *command])
        return code, mark.exists()

    def test_local_training_uses_the_same_gate(self):
        self.assertEqual(self.local("invented-writer-1", LOCKED), (2, False))
        self.assertEqual(self.local(None), (2, False))
        self.assertEqual(self.local("invented-writer-1", command=[sys.executable, "-c", "pass"]), (2, False))
        self.assertEqual(self.local("invented-writer-1"), (0, True))
        self.assertIn('"CLEAN"', (Path(self.tmp.name) / "train-local.jsonl").read_text())


class RegistryTest(unittest.TestCase):
    def fetch(self, config, replies):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.toml"
            if config is not None:
                path.write_text(config)
            out = Path(temp) / "out"
            out.mkdir()

            def gh(url, *, raw=False):
                reply = replies[url.split("?")[0]]
                if isinstance(reply, Exception):
                    raise reply
                return reply
            with mock.patch.object(train_gate, "REGISTRY_FILE", str(path)), mock.patch.object(train_gate, "_gh", gh):
                return train_gate.fetch_registry(out), sorted(p.name for p in out.iterdir())

    def test_the_registry_is_fetched_at_its_main_commit_or_the_run_is_refused(self):
        good = 'repository = "example/registry"\npath = "tables/v1"\nstart_path = "weights/v1"\n'
        base = "repos/example/registry"
        listing = [{"name": "check_train.py", "type": "file", "size": 4}, {"name": "README.md", "type": "file", "size": 9}]
        replies = {f"{base}/commits/main": json.dumps({"sha": "b" * 40}).encode(),
                   f"{base}/contents/tables/v1": json.dumps(listing).encode(),
                   f"{base}/contents/tables/v1/check_train.py": b"pass",
                   f"{base}/contents/weights/v1": json.dumps([
                       {"name": "check_start.py", "type": "file", "size": 4},
                       {"name": "BANNED_WEIGHTS.tsv", "type": "file", "size": 3}]).encode(),
                   f"{base}/contents/weights/v1/check_start.py": b"pass",
                   f"{base}/contents/weights/v1/BANNED_WEIGHTS.tsv": b"sha"}
        self.assertEqual(self.fetch(good, replies), ("b" * 40, ["check_train.py", "start"]))
        for config, change in ((None, {}), ("repository = 1", {}), (good, {f"{base}/commits/main": OSError()}),
                               (good, {f"{base}/contents/tables/v1/check_train.py": b"cut"}),
                               (good, {f"{base}/contents/tables/v1": b"[]"}),
                               (good, {f"{base}/contents/weights/v1": b"[]"}),
                               (good.replace("start_path", "other"), {})):
            with self.subTest(config=config, change=change), self.assertRaises(Refused):
                self.fetch(config, {**replies, **change})


if __name__ == "__main__":
    unittest.main()
