import unittest
from pathlib import Path

from birdvision.verify_run import replay, same


class ReplayTests(unittest.TestCase):
    def test_nested_scores_reject_changed_validation_or_missing_fields(self):
        report = {"val": {"top1": 0.95, "macro_f1": 0.94}, "test": {"top1": 0.96}}
        same({"val": {"top1": 0.95000001, "macro_f1": 0.94}, "test": {"top1": 0.96}},
             report, "run")
        with self.assertRaisesRegex(ValueError, "run.val.top1"):
            same({"val": {"top1": 0.9, "macro_f1": 0.94}, "test": {"top1": 0.96}},
                 report, "run")
        with self.assertRaisesRegex(ValueError, "different fields"):
            same({"val": {"top1": 0.95, "macro_f1": 0.94}}, report, "run")

    def test_instance_replay_does_not_accept_unverified_fixture_as_official_test(self):
        no_files = Path("fixture-does-not-exist")
        with self.assertRaisesRegex(ValueError, "verified official raw directory"):
            replay(no_files, no_files, no_files, no_files, no_files, "instance")


if __name__ == "__main__":
    unittest.main()
