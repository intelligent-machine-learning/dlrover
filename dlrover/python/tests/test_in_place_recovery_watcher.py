# Copyright 2026 The DLRover Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import shutil
import tempfile
import threading
import unittest

from dlrover.python.elastic_agent.in_place_recovery_files import (
    atomic_write_bytes,
    atomic_write_json,
    ensure_recovery_layout,
)
from dlrover.python.elastic_agent.in_place_recovery_protocol import (
    RecoveryFileLayout,
    RecoveryReplacement,
    RecoveryRequest,
)
from dlrover.python.elastic_agent.in_place_recovery_watcher import (
    ConflictingRequestError,
    LocalRequestWatcher,
)


class LocalRequestWatcherTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="dlrover-watcher-test-"))
        self.layout = RecoveryFileLayout(self.temp_dir / "job")
        ensure_recovery_layout(self.layout)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _request(
        self,
        generation,
        *,
        command_id=None,
        run_id="job-1",
        checkpoint_id="iter-10",
    ):
        return RecoveryRequest(
            command_id=command_id or f"command-{generation}",
            run_id=run_id,
            generation=generation,
            failed_logical_ranks=(2,),
            replacements=(RecoveryReplacement(2, f"replacement-{generation}"),),
            checkpoint_id=checkpoint_id,
            topology_digest="sha256:topology",
            deadline_ms=1770000123456 + generation,
        )

    def _write_request(self, request):
        atomic_write_json(
            self.layout.request_path(request.generation), request.to_dict()
        )

    def test_poll_dispatches_in_generation_order_and_deduplicates(self):
        delivered = []
        watcher = LocalRequestWatcher(
            self.layout, delivered.append, run_id="job-1"
        )
        request_two = self._request(2)
        request_one = self._request(1)
        self._write_request(request_two)
        self._write_request(request_one)

        self.assertEqual(watcher.poll_once(), 2)
        self.assertEqual(
            [request.generation for request in delivered], [1, 2]
        )
        self.assertEqual(watcher.current_generation, 2)
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(delivered), 2)

    def test_stale_and_wrong_run_requests_are_not_dispatched(self):
        delivered = []
        errors = []
        watcher = LocalRequestWatcher(
            self.layout,
            delivered.append,
            run_id="job-1",
            current_generation=2,
            on_error=lambda path, error: errors.append((path, error)),
        )
        self._write_request(self._request(1))
        self._write_request(self._request(3, run_id="other-job"))

        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(delivered, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("belongs to run", str(errors[0][1]))

    def test_conflicting_rewrite_is_rejected_after_acceptance(self):
        delivered = []
        errors = []
        watcher = LocalRequestWatcher(
            self.layout,
            delivered.append,
            run_id="job-1",
            on_error=lambda path, error: errors.append((path, error)),
        )
        original = self._request(1)
        self._write_request(original)
        self.assertEqual(watcher.poll_once(), 1)

        conflicting = self._request(1, command_id="different-command")
        self._write_request(conflicting)
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(delivered, [original])
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0][1], ConflictingRequestError)

        # The same conflicting file is reported only once per file version.
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(errors), 1)

    def test_malformed_request_is_reported_and_fixed_file_can_be_retried(self):
        delivered = []
        errors = []
        watcher = LocalRequestWatcher(
            self.layout,
            delivered.append,
            run_id="job-1",
            on_error=lambda path, error: errors.append((path, error)),
        )
        path = self.layout.request_path(1)
        atomic_write_bytes(path, b"not-json")
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(errors), 1)
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(errors), 1)

        request = self._request(1)
        self._write_request(request)
        self.assertEqual(watcher.poll_once(), 1)
        self.assertEqual(delivered, [request])

    def test_filename_and_payload_generation_must_match(self):
        delivered = []
        errors = []
        watcher = LocalRequestWatcher(
            self.layout,
            delivered.append,
            on_error=lambda path, error: errors.append((path, error)),
        )
        request = self._request(2)
        atomic_write_json(self.layout.request_path(1), request.to_dict())
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(delivered, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("does not match", str(errors[0][1]))

    def test_callback_failure_is_reported_without_repeated_dispatch(self):
        calls = []
        errors = []

        def callback(request):
            calls.append(request)
            raise RuntimeError("worker recovery failed")

        watcher = LocalRequestWatcher(
            self.layout,
            callback,
            on_error=lambda path, error: errors.append((path, error)),
        )
        request = self._request(1)
        self._write_request(request)
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(watcher.poll_once(), 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("worker recovery failed", str(errors[0][1]))

    def test_background_watcher_stops_and_dispatches(self):
        delivered = []
        received = threading.Event()

        def callback(request):
            delivered.append(request)
            received.set()

        watcher = LocalRequestWatcher(
            self.layout,
            callback,
            run_id="job-1",
            poll_interval_seconds=0.01,
        )
        watcher.start()
        try:
            self._write_request(self._request(1))
            self.assertTrue(received.wait(timeout=2), "request was not dispatched")
            self.assertTrue(watcher.is_running)
        finally:
            watcher.stop(timeout=2)
        self.assertFalse(watcher.is_running)
        self.assertEqual([item.generation for item in delivered], [1])

    def test_generation_can_be_advanced_but_not_rewound(self):
        watcher = LocalRequestWatcher(self.layout, lambda request: None)
        watcher.set_current_generation(4)
        self.assertEqual(watcher.current_generation, 4)
        with self.assertRaises(ValueError):
            watcher.set_current_generation(3)


if __name__ == "__main__":
    unittest.main()

