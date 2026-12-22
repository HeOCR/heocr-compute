"""The VLM pod launcher's exit-code handling, run for real under bash with stand-in tools.

No pod is started: the launcher tool, the ten-minute check and the collector are small local stubs.
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCHER_DIR = Path(__file__).resolve().parents[1] / "experiments" / "vlm" / "launcher"
HELPER = LAUNCHER_DIR / "run_and_log_rc.sh"
TEMPLATE = LAUNCHER_DIR / "launch_pod_template.sh"
LINE = r"^\d\d:\d\d:\d\d {} exit {}$"

REMOTE_STUB = """\
import os, sys
with open(os.environ["STUB_CALLS"], "a") as f:
    f.write("remote " + " ".join(sys.argv[1:]) + " env=" + str("STUB_FROM_ENV_FILE" in os.environ) + "\\n")
mode = os.environ.get("STUB_REMOTE", "launch")
if "--dry-run" in sys.argv:
    print("dry run: nothing started")
    sys.exit(0)
if mode == "capacity":
    print("error (RunPodError: There are no longer any instances available with the requested specifications.)")
    sys.exit(1)
if mode == "fail":
    print("error (something else)")
    sys.exit(1)
print("run 20990101-000000-abcd started")
"""

TOOL_STUB = """\
import os, sys
name = {name!r}
with open(os.environ["STUB_CALLS"], "a") as f:
    f.write(name + " " + " ".join(sys.argv[1:]) + "\\n")
print(name + " ran")
sys.exit(int(os.environ.get({rc_var!r}, "0")))
"""


def read_lines(path):
    return path.read_text().splitlines() if path.exists() else []


class RunAndLogRcTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.log = self.d / "launch.log"

    def tearDown(self):
        self.tmp.cleanup()

    def run_helper(self, *args):
        return subprocess.run(["bash", str(HELPER), *args], capture_output=True, text=True, timeout=30)

    def test_failing_command_logs_and_returns_its_status(self):
        p = self.run_helper(str(self.log), "collector", "--", "sh", "-c", "exit 3")
        self.assertEqual(p.returncode, 3)
        lines = read_lines(self.log)
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], LINE.format("collector", 3))

    def test_succeeding_command_logs_zero(self):
        p = self.run_helper(str(self.log), "collector", "--", "sh", "-c", "echo out; exit 0")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout.strip(), "out")
        self.assertRegex(read_lines(self.log)[0], LINE.format("collector", 0))

    def test_appends(self):
        self.log.write_text("earlier line\n")
        self.run_helper(str(self.log), "a", "--", "true")
        self.run_helper(str(self.log), "b", "--", "false")
        lines = read_lines(self.log)
        self.assertEqual(lines[0], "earlier line")
        self.assertRegex(lines[1], LINE.format("a", 0))
        self.assertRegex(lines[2], LINE.format("b", 1))

    def test_bad_usage(self):
        p = self.run_helper(str(self.log), "collector", "sh", "-c", "exit 3")
        self.assertEqual(p.returncode, 2)
        self.assertFalse(self.log.exists())


class LaunchTemplateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.work = d / "work"
        self.work.mkdir()
        (self.work / "remote.py").write_text(REMOTE_STUB)
        (self.work / "live-log-at-ten.py").write_text(TOOL_STUB.format(name="ten", rc_var="STUB_TEN_RC"))
        (self.work / "await-return.py").write_text(TOOL_STUB.format(name="collect", rc_var="STUB_COLLECT_RC"))
        self.env_file = d / "storage.env"
        self.env_file.write_text("STUB_FROM_ENV_FILE=invented-not-a-secret\n")
        self.calls = d / "calls.txt"
        self.results = d / "results"
        self.base_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "STUB_CALLS": str(self.calls),
            "VLM_MANIFEST": str(d / "recipe.json"),
            "VLM_STAGING_ROOT": str(d / "staging"),
            "VLM_PINS": str(d / "pins.json"),
            "VLM_PURPOSE": "train",
            "VLM_TRAIN_LIST": "list.tar:invented.jsonl",
            "VLM_TRAIN_KIND": "other",
            "VLM_JOB": "in/job.sh",
            "VLM_PLANS": "Invented GPU A|community|1.0;Invented GPU B|secure|1.2",
            "VLM_WORK_DIR": str(self.work),
            "VLM_PYTHON": sys.executable,
            "VLM_HOST_PYTHON": sys.executable,
            "VLM_REMOTE_PY": "remote.py",
            "VLM_LIVE_LOG_PY": "live-log-at-ten.py",
            "VLM_AWAIT_PY": "await-return.py",
            "VLM_ENV_FILE": str(self.env_file),
            "VLM_ARCHIVE_CREDENTIALS": str(d / "archive-credential.json"),
            "VLM_KEEP_AWAKE": "",
            "VLM_WINDOW_S": "0",
            "VLM_RETRY_SLEEP_S": "0",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def launch(self, *extra, **env):
        p = subprocess.run(["bash", str(TEMPLATE), str(self.results), "2", "10", *extra],
                           env={**self.base_env, **env}, capture_output=True, text=True, timeout=60)
        return p

    def calls_of(self, tool):
        return [line for line in read_lines(self.calls) if line.startswith(tool + " ")]

    def test_dry_run_checks_every_plan_and_collects_nothing(self):
        p = self.launch("--dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)
        log = (self.results / "dry-launch.log").read_text()
        self.assertIn("dry run passed on Invented GPU A community", log)
        self.assertIn("dry run passed on Invented GPU B secure", log)
        remote = self.calls_of("remote")
        self.assertEqual(len(remote), 2)
        self.assertTrue(all("--dry-run" in c and "env=True" in c for c in remote))
        self.assertIn("--community", remote[0])
        self.assertNotIn("--community", remote[1])
        self.assertIn("--root " + self.base_env["VLM_STAGING_ROOT"], remote[0])
        self.assertIn("--r2-archive-credentials " + self.base_env["VLM_ARCHIVE_CREDENTIALS"], remote[0])
        self.assertIn("bash in/job.sh 4500;", remote[0])  # 2 h x 3600 - 2700
        self.assertIn("--run-cap 2.75", remote[0])  # 1.0 x (2 + 0.75)
        self.assertEqual(self.calls_of("collect"), [])
        self.assertFalse((self.results / "launch.log").exists())
        self.assertFalse((self.results / "run.id").exists())

    def test_failing_collector_is_logged_and_propagated(self):
        p = self.launch(STUB_COLLECT_RC="3")
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertEqual((self.results / "run.id").read_text().strip(), "20990101-000000-abcd")
        lines = read_lines(self.results / "launch.log")
        self.assertRegex(lines[-1], LINE.format("collector", 3))
        self.assertTrue(any(re.match(LINE.format("ten-minute-check", 0), line) for line in lines))
        collect = self.calls_of("collect")
        self.assertEqual(len(collect), 1)
        self.assertIn(str(self.results / "run.id"), collect[0])
        self.assertIn("collect ran", (self.results / "collect.log").read_text())

    def test_succeeding_collector_exits_zero(self):
        p = self.launch(STUB_COLLECT_RC="0")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertRegex(read_lines(self.results / "launch.log")[-1], LINE.format("collector", 0))

    def test_failing_ten_minute_check_still_collects(self):
        p = self.launch(STUB_TEN_RC="5", STUB_COLLECT_RC="0")
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = read_lines(self.results / "launch.log")
        self.assertTrue(any(re.match(LINE.format("ten-minute-check", 5), line) for line in lines))
        self.assertRegex(lines[-1], LINE.format("collector", 0))

    def test_no_capacity_stops_with_failure(self):
        p = self.launch(STUB_REMOTE="capacity")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(len(self.calls_of("remote")), 2)
        self.assertIn("no capacity within", read_lines(self.results / "launch.log")[-1])
        self.assertEqual(self.calls_of("collect"), [])

    def test_other_launch_failure_stops_at_once(self):
        p = self.launch(STUB_REMOTE="fail")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(len(self.calls_of("remote")), 1)
        self.assertEqual(self.calls_of("collect"), [])

    def test_missing_setting_is_a_usage_error(self):
        p = self.launch(VLM_ENV_FILE="")
        self.assertEqual(p.returncode, 2)
        self.assertIn("VLM_ENV_FILE", p.stderr)
        self.assertEqual(self.calls_of("remote"), [])

    def test_env_file_contents_never_logged(self):
        self.launch(STUB_COLLECT_RC="0")
        for f in self.results.rglob("*"):
            if f.is_file():
                self.assertNotIn("invented-not-a-secret", f.read_text(), f.name)

    def test_no_status_read_after_a_command_substitution(self):
        # The bug this template replaces: "$(date ...) collector exit $?" logs date's status.
        for script in (TEMPLATE, HELPER):
            code = [line for line in script.read_text().splitlines() if not line.lstrip().startswith("#")]
            for line in code:
                self.assertIsNone(re.search(r"\$\(.*\$\?", line), f"{script.name}: {line}")


if __name__ == "__main__":
    unittest.main()
