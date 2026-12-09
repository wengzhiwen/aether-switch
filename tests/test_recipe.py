"""Read-only operation evidence tests; no operator files, models or services."""
import fcntl
import json
from pathlib import Path
import tempfile
import unittest

from server_manager.recipe import settled_operation


class OperationEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.record = self.root / "operation.json"
        self.lock = self.root / "operation.lock"
        self.lock.touch()
        self.write(state="copied", local_closed=True,
                   events=[{"state": "succeeded", "sequence": 1}], acked_sequence=1)

    def write(self, **record):
        self.record.write_text(json.dumps(record))

    def settled(self, **options):
        defaults = dict(terminal_states={"copied", "published", "failed"},
                        event_terminal_states={"succeeded", "failed_terminal"},
                        require_io_closed=True)
        defaults.update(options)
        return settled_operation(self.record, self.lock, **defaults)

    def test_completed_and_acknowledged_io_is_read_only(self):
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in [self.record, self.lock]}
        self.assertTrue(self.settled())
        self.assertEqual(before, {path: (path.read_bytes(), path.stat().st_mtime_ns)
                                  for path in before})

    def test_metadata_completion_can_omit_io_flag_but_needs_ack_evidence(self):
        self.write(state="published", events=[], acked_sequence=0)
        self.assertTrue(self.settled(require_io_closed=False))
        self.assertFalse(self.settled())

    def test_running_or_unknown_states_are_not_settled(self):
        for state in ["queued", "accepted", "sending", "verifying", "unknown"]:
            with self.subTest(state=state):
                self.write(state=state, local_closed=True, events=[], acked_sequence=0)
                self.assertFalse(self.settled())

    def test_io_closure_requires_literal_true(self):
        for closed in [False, None, 1, "true"]:
            with self.subTest(closed=closed):
                self.write(state="copied", local_closed=closed, events=[], acked_sequence=0)
                self.assertFalse(self.settled())
                self.assertFalse(self.settled(require_io_closed=False))

    def test_ack_covers_every_event_even_when_sequences_repeat(self):
        for acked, expected in [(0, False), (1, False), (2, True)]:
            with self.subTest(acked=acked):
                self.write(state="copied", local_closed=True,
                           events=[{"state": "succeeded", "sequence": 1}] * 2,
                           acked_sequence=acked)
                self.assertEqual(self.settled(), expected)

    def test_ack_must_be_a_valid_count(self):
        for acked in [-1, True, "1", None, 2]:
            with self.subTest(acked=acked):
                self.write(state="copied", local_closed=True,
                           events=[{"state": "succeeded"}], acked_sequence=acked)
                self.assertFalse(self.settled())

    def test_unknown_event_is_not_cleared_by_an_ack(self):
        self.write(state="copied", local_closed=True,
                   events=[{"state": "unknown"}], acked_sequence=1)
        self.assertFalse(self.settled(event_terminal_states={"unknown"}))

    def test_incomplete_or_malformed_evidence_is_not_settled(self):
        for events in [None, {}, [None], [{}], [{"state": "sending"}]]:
            with self.subTest(events=events):
                self.write(state="copied", local_closed=True, events=events,
                           acked_sequence=len(events) if isinstance(events, list) else 0)
                self.assertFalse(self.settled())
        self.write(state="copied", local_closed=True, events=[])
        self.assertFalse(self.settled())
        self.record.write_text("{")
        self.assertFalse(self.settled())

    def test_exclusive_publisher_lock_blocks_terminal_record(self):
        with self.lock.open("rb") as publisher:
            fcntl.flock(publisher.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(self.settled())
        self.assertTrue(self.settled())

    def test_current_record_is_read_after_locking(self):
        self.write(state="sending", local_closed=False, events=[], acked_sequence=0)
        self.assertFalse(self.settled())

    def test_result_validation_runs_while_publisher_is_excluded(self):
        def verify(record):
            self.assertEqual(record["state"], "copied")
            with self.lock.open("rb") as publisher:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(publisher.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        self.assertTrue(self.settled(verify_result=verify))
        self.assertFalse(self.settled(verify_result=lambda _: 1))
        self.assertFalse(self.settled(verify_result=lambda value: value["missing"]))
        self.assertFalse(self.settled(verify_result=lambda value: value["events"].missing))

    def test_missing_files_and_symlinks_are_not_created_or_followed(self):
        self.lock.unlink()
        self.assertFalse(self.settled())
        self.assertFalse(self.lock.exists())
        target = self.root / "real.lock"
        target.touch()
        self.lock.symlink_to(target)
        self.assertFalse(self.settled())
        self.lock.unlink()
        self.lock.touch()
        self.record.rename(self.root / "real.json")
        self.record.symlink_to(self.root / "real.json")
        self.assertFalse(self.settled())


if __name__ == "__main__":
    unittest.main()
