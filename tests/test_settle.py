import datetime as dt
import socket
import tempfile
import unittest
from pathlib import Path

from heocr_compute.remote.api import RunPodError
from heocr_compute.remote.ledger import Ledger
from heocr_compute.remote.runner import settle_dead_reservations

NOW = dt.datetime(2026, 12, 2, 20, 0, tzinfo=dt.timezone.utc)


class Api:
    def __init__(self, live=(), billed=0.5, fail=False):
        self.live, self.billed, self.fail = set(live), billed, fail

    def list_pods(self, *, include_cluster_pods=False):
        if self.fail:
            raise RunPodError("down")
        return [{"id": p} for p in self.live]

    def billed_usd(self, pod_id, start, end):
        return self.billed


class SettleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Ledger(Path(self.tmp.name) / "spend.jsonl", now=lambda: NOW)

    def tearDown(self):
        self.tmp.cleanup()

    def reserve(self, rid, hours_ago, hours_max=1.0, pod=None, pid=999999):
        start = NOW - dt.timedelta(hours=hours_ago)
        self.ledger.append({"event": "reserve", "run_id": rid, "date": start.isoformat(timespec="seconds"), "pid": pid,
                            "host": socket.gethostname(), "profile": "gpu", "pod_type": "G", "usd_est": 3.0, "hours_max": hours_max})
        if pod:
            self.ledger.append({"event": "pod", "run_id": rid, "pod_id": pod, "usd_per_hr": 1.0})

    def run_settle(self, api, **kw):
        before = (Path(self.ledger.path)).read_bytes()
        out = []
        done = settle_dead_reservations(api, self.ledger, now=lambda: NOW, out=out.append, pid_alive=lambda p: False, **kw)
        after = Path(self.ledger.path).read_bytes()
        self.assertTrue(after.startswith(before))                     # nothing already written is changed
        return done, out

    def test_a_dead_reservation_is_settled_from_billing_and_stops_counting(self):
        self.reserve("old", 5, pod="gone")
        self.assertEqual(self.ledger.open_reservations_usd(), 3.0)
        done, _ = self.run_settle(Api(billed=0.4321))
        self.assertEqual(done, ["old"])
        final = self.ledger.runs()["old"]["final"]
        self.assertEqual((final["status"], final["usd"], final["usd_source"], final["pod_id"]),
                         ("settled_after_the_fact", 0.4321, "provider_billing", "gone"))
        self.assertEqual(self.ledger.open_reservations_usd(), 0.0)

    def test_live_pods_and_reservations_inside_hours_max_are_left_alone(self):
        self.reserve("live", 5, pod="alive")
        self.reserve("fresh", 0.5, hours_max=1.0, pod="gone2")
        done, _ = self.run_settle(Api(live={"alive"}))
        self.assertEqual(done, [])
        self.assertEqual(self.ledger.open_reservations_usd(), 6.0)

    def test_billing_that_cannot_be_read_is_never_guessed(self):
        self.reserve("old", 5, pod="gone")
        done, out = self.run_settle(Api(billed=None))
        self.assertEqual(done, [])
        self.assertTrue(any("not readable" in line for line in out))
        self.assertNotIn("final", self.ledger.runs()["old"])

    def test_a_reservation_with_no_pod_is_closed_at_zero_unless_its_runner_is_alive(self):
        self.reserve("nopod", 5)
        done = settle_dead_reservations(Api(), self.ledger, now=lambda: NOW, out=lambda *_: None, pid_alive=lambda p: True)
        self.assertEqual(done, [])                                      # its runner is still alive on this machine
        done, _ = self.run_settle(Api())
        self.assertEqual(done, ["nopod"])
        self.assertEqual(self.ledger.runs()["nopod"]["final"]["usd"], 0.0)

    def test_dry_run_writes_nothing_and_an_unverified_pod_list_stops_everything(self):
        self.reserve("old", 5, pod="gone")
        done, _ = self.run_settle(Api(), dry_run=True)
        self.assertEqual(done, ["old"])
        self.assertNotIn("final", self.ledger.runs()["old"])
        done, out = self.run_settle(Api(fail=True))
        self.assertEqual(done, [])
        self.assertTrue(any("not verified" in line for line in out))


if __name__ == "__main__":
    unittest.main()
