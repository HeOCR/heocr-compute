"""Offline spend and admission regressions. All numbers and identifiers are invented."""
import datetime as dt
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from heocr_compute.remote import budget, cli, hf_train, runner
from heocr_compute.remote.ledger import Ledger


class SpendReconciliation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.start = dt.datetime(2025, 1, 15, tzinfo=dt.timezone.utc)
        self.now = self.start
        self.ledger = Ledger(Path(folder.name) / "events", now=lambda: self.now, account="sample")
        self.ledger.reserve("run", pod_type="example", usd_est=9, hours_max=4,
                            deadman_utc=(self.start + dt.timedelta(hours=4)).isoformat())
        self.ledger.pod("run", pod_id="machine", usd_per_hr=2, created_utc=self.start.isoformat())
        self.now += dt.timedelta(hours=3)
        self.api = Mock()

    def collect(self, amount, *, finished=True):
        self.api.billed_usd.return_value = amount
        receipt = {"finished_utc": (self.start + dt.timedelta(hours=2)).isoformat(),
                   "status": "ok"} if finished else None
        hf_train.settle_collection(self.api, self.ledger, "run", self.ledger.runs()["run"],
                                   "machine", "revision", receipt)

    def test_first_positive_read_is_only_a_lower_bound(self):
        self.collect(0.75)
        final = self.ledger.events()[-1]
        self.assertEqual((final["usd_per_hr"], final["hours"], final["provider_usd"]), (2, 2, 0.75))
        self.assertEqual((final["runtime_usd"], final["usd"]), (4, 4))
        self.assertEqual(final["usd_method"], "max_provider_or_runtime")
        self.assertEqual(self.ledger.month_to_date()["spent"], 4)

    def test_delayed_billing_can_raise_but_never_lower_the_original_month(self):
        self.collect(0.75)
        original = self.ledger.path.read_bytes()
        self.now = self.now.replace(month=2)
        self.api.billed_usd.return_value = 4.25
        with patch.object(cli, "_connect", return_value=(self.api, self.ledger)), patch("sys.stdout", io.StringIO()):
            cli.main(["spend", "--refresh-billing", "run", "--month", "2025-01"])
        self.assertTrue(self.ledger.path.read_bytes().startswith(original))
        self.assertEqual(self.ledger.month_to_date("2025-01")["total"], 4.25)
        self.assertEqual(self.ledger.month_to_date()["total"], 0)
        self.api.billed_usd.return_value = 1
        self.assertFalse(runner.refresh_billing(self.api, self.ledger, "run"))
        self.assertEqual(self.ledger.runs()["run"]["final"]["usd"], 4.25)

    def test_existing_lines_change_admission_without_rewriting_history(self):
        self.ledger.append(dict(event="final", run_id="run", status="failed", usd=0.75, hours=2,
                                usd_source="provider_billing", hours_source="worker_receipt"))
        original = self.ledger.path.read_bytes()
        total = self.ledger.month_to_date()["total"]
        self.assertEqual(total, 4)
        quote = budget.quote(compute_usd_per_hour=1, disk_gb=0, wall_hours=1, balance=50,
                             month_spent=total, month_cap=5)
        with self.assertRaisesRegex(budget.BudgetRefused, "monthly cap"):
            budget.check(quote)
        self.assertEqual(self.ledger.path.read_bytes(), original)
        other = Ledger(self.ledger.path, now=lambda: self.now, account="other")
        self.assertEqual(other.month_to_date()["total"], 0)
        with self.assertRaises(ValueError):
            runner.refresh_billing(self.api, other, "run")
        self.api.billed_usd.assert_not_called()

    def test_pending_billing_retains_the_reservation_and_measured_usage(self):
        self.collect(None)
        self.collect(0)
        self.assertEqual(self.ledger.open_reservations_usd(), 9)
        self.assertEqual(self.ledger.runs()["run"]["usage"]["runtime_usd"], 4)
        self.assertEqual(len([e for e in self.ledger.events() if e["event"] == "usage"]), 1)
        self.collect(1)
        self.assertEqual(self.ledger.month_to_date()["total"], 4)
        self.assertEqual(self.ledger.open_reservations_usd(), 0)

    def test_no_floor_from_deadline_and_no_discount_for_late_receipt(self):
        self.collect(4.50, finished=False)
        self.assertEqual(self.ledger.month_to_date()["spent"], 4.50)
        self.assertEqual(self.ledger.runs()["run"]["final"]["usd_method"], "provider_only")
        self.collect(1)
        self.assertEqual(self.ledger.month_to_date()["spent"], 4.50)

    def test_sweeper_preserves_independent_hours_after_pending_collection(self):
        self.collect(None)
        self.now += dt.timedelta(hours=2)
        self.api.list_pods.return_value = []
        self.api.billed_usd.return_value = 0
        self.assertEqual(runner.settle_dead_reservations(self.api, self.ledger, now=lambda: self.now), [])
        self.api.billed_usd.return_value = 0.25
        runner.settle_dead_reservations(self.api, self.ledger, now=lambda: self.now)
        event = self.ledger.events()[-1]
        self.assertEqual((event["hours"], event["provider_usd"], event["usd"]), (2, 0.25, 4))

    def test_provider_only_for_missing_rate_or_nonmeasured_time(self):
        for rate, source in [(None, "worker_receipt"), (0, "worker_receipt"),
                             (2, "derived_from_bill"), (2, "observation_or_deadline_bound")]:
            with self.subTest(rate=rate, source=source):
                self.ledger.pod("run", pod_id="machine", usd_per_hr=rate)
                self.ledger.final("run", pod_type="example", status="ok", hours=3, usd=0.2,
                                  usd_source="provider_billing", hours_source=source, usd_per_hr=rate)
                self.assertEqual(self.ledger.month_to_date()["spent"], 0.2)

    def test_failed_refresh_does_not_change_history(self):
        self.collect(0.75)
        original = self.ledger.path.read_bytes()
        for missing in [None, 0, float("nan")]:
            self.api.billed_usd.return_value = missing
            with self.assertRaises(ValueError):
                runner.refresh_billing(self.api, self.ledger, "run")
        self.assertEqual(self.ledger.path.read_bytes(), original)

    def test_late_receipt_replaces_bill_derived_hours_in_original_month(self):
        self.now += dt.timedelta(hours=2)
        self.api.list_pods.return_value = []
        self.api.billed_usd.return_value = 0.25
        runner.settle_dead_reservations(self.api, self.ledger, now=lambda: self.now)
        self.assertEqual(self.ledger.month_to_date()["spent"], 0.25)
        self.now = self.now.replace(month=2)
        self.collect(None)
        self.assertEqual(self.ledger.month_to_date("2025-01")["spent"], 4)
        self.assertEqual(self.ledger.month_to_date()["spent"], 0)
