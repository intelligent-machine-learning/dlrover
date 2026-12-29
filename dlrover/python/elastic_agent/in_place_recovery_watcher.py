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

"""Polling watcher for node-local in-place recovery requests.

The DLRover agent publishes a complete ``generation-XXXXXXXX.json`` request
with the atomic file helpers.  A recovery-aware training process (or an agent
adapter that forwards requests to one) can use this watcher to observe those
files.  The watcher validates the protocol before dispatching a request and
keeps generation handling monotonic, so an old file or a repeated poll cannot
start recovery twice.

This module is deliberately opt-in.  Constructing a ``LocalRequestWatcher``
does not change the ordinary worker-group restart path; callers must start it
when the recovery feature gate is enabled.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import threading
from typing import Callable, Dict, List, Optional, Tuple

from dlrover.python.elastic_agent.in_place_recovery_files import (
    DEFAULT_MAX_JSON_BYTES,
    RecoveryFileError,
    ensure_recovery_layout,
    read_json,
)
from dlrover.python.elastic_agent.in_place_recovery_protocol import (
    RecoveryFileLayout,
    RecoveryProtocolError,
    RecoveryRequest,
)


_REQUEST_NAME = re.compile(r"^generation-(?P<generation>[0-9]{8})\.json$")


class RequestWatcherError(RecoveryProtocolError):
    """Raised when a request cannot be accepted by the watcher."""


class ConflictingRequestError(RequestWatcherError):
    """Raised when two different requests claim the same generation."""


RequestCallback = Callable[[RecoveryRequest], None]
RequestErrorCallback = Callable[[Path, Exception], None]


class LocalRequestWatcher:
    """Watch and dispatch validated recovery requests from local files.

    ``poll_once`` is exposed for deterministic tests and event-loop users.
    ``start`` runs the same operation in a daemon thread and ``stop`` wakes it
    immediately.  Requests are processed in ascending generation order.

    A request is accepted at most once per generation.  Re-reading the same
    atomic document is ignored.  Replacing an already accepted generation
    with a different command is reported as a conflict instead of being
    dispatched.  Requests older than ``current_generation`` are ignored.
    """

    def __init__(
        self,
        layout: RecoveryFileLayout,
        callback: RequestCallback,
        *,
        run_id: Optional[str] = None,
        current_generation: int = 0,
        poll_interval_seconds: float = 0.5,
        on_error: Optional[RequestErrorCallback] = None,
        max_bytes: int = DEFAULT_MAX_JSON_BYTES,
    ) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if run_id is not None and (
            not isinstance(run_id, str) or not run_id.strip()
        ):
            raise ValueError("run_id must be a non-empty string")
        if type(current_generation) is not int or current_generation < 0:
            raise ValueError("current_generation must be a non-negative integer")
        if isinstance(poll_interval_seconds, bool):
            raise ValueError("poll_interval_seconds must be positive")
        try:
            interval = float(poll_interval_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("poll_interval_seconds must be finite") from exc
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("poll_interval_seconds must be finite and positive")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")

        self._layout = layout
        self._callback = callback
        self._run_id = run_id
        self._current_generation = current_generation
        self._poll_interval_seconds = interval
        self._on_error = on_error
        self._max_bytes = max_bytes

        self._accepted_requests: Dict[int, str] = {}
        self._reported_errors = set()
        self._errors: List[Tuple[Path, Exception]] = []
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def current_generation(self) -> int:
        with self._state_lock:
            return self._current_generation

    @property
    def errors(self) -> Tuple[Tuple[Path, Exception], ...]:
        with self._state_lock:
            return tuple(self._errors)

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def set_current_generation(self, generation: int) -> None:
        """Advance the baseline generation after external recovery work."""
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        with self._state_lock:
            if generation < self._current_generation:
                raise ValueError("generation cannot move backwards")
            self._current_generation = generation

    def start(self) -> None:
        """Start the background watcher, idempotently."""
        ensure_recovery_layout(self._layout)
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="dlrover-in-place-recovery-watcher",
                daemon=True,
            )
            self._thread.start()

    def stop(self, *, timeout: Optional[float] = None) -> None:
        """Stop the background watcher and wait for its polling loop."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        if thread is not None and not thread.is_alive():
            with self._state_lock:
                if self._thread is thread:
                    self._thread = None

    def poll_once(self) -> int:
        """Process currently visible request files and return dispatch count."""
        ensure_recovery_layout(self._layout)
        request_dir = self._layout.root / "requests"
        try:
            entries = tuple(request_dir.iterdir())
        except FileNotFoundError:
            return 0
        except OSError as exc:
            self._report_error(request_dir, RecoveryFileError(str(exc)))
            return 0

        dispatched = 0
        for entry in sorted(entries, key=lambda item: item.name):
            match = _REQUEST_NAME.match(entry.name)
            if match is None:
                continue
            generation = int(match.group("generation"))
            try:
                request = self._read_request(entry, generation)
            except FileNotFoundError:
                # A concurrent cleanup may remove the file after it was
                # listed.  The next poll will see a replacement if one exists.
                continue
            except (RecoveryFileError, RecoveryProtocolError) as exc:
                self._report_error(entry, exc)
                continue

            action = self._classify(request)
            if action == "ignore":
                continue
            if action == "conflict":
                self._report_error(
                    entry,
                    ConflictingRequestError(
                        f"multiple recovery requests claim generation "
                        f"{request.generation}"
                    ),
                )
                continue

            # Mark the generation before invoking user code.  A callback that
            # fails must not be called repeatedly by every polling interval;
            # the error handler can request a normal worker restart instead.
            with self._state_lock:
                self._accepted_requests[request.generation] = request.digest
                self._current_generation = max(
                    self._current_generation, request.generation
                )
            try:
                self._callback(request)
            except Exception as exc:
                self._report_error(entry, exc)
                break
            dispatched += 1
        return dispatched

    def _read_request(self, path: Path, filename_generation: int) -> RecoveryRequest:
        payload = read_json(path, max_bytes=self._max_bytes)
        if payload is None:
            raise FileNotFoundError(path)
        request = RecoveryRequest.from_json(json.dumps(payload))
        if request.generation != filename_generation:
            raise RequestWatcherError(
                f"request filename generation {filename_generation} does not match "
                f"payload generation {request.generation}"
            )
        if self._run_id is not None and request.run_id != self._run_id:
            raise RequestWatcherError(
                f"request belongs to run {request.run_id!r}, expected {self._run_id!r}"
            )
        return request

    def _classify(self, request: RecoveryRequest) -> str:
        with self._state_lock:
            accepted_digest = self._accepted_requests.get(request.generation)
            current_generation = self._current_generation
        if accepted_digest is not None:
            if accepted_digest == request.digest:
                return "ignore"
            return "conflict"
        if request.generation <= current_generation:
            return "ignore"
        return "dispatch"

    def _report_error(self, path: Path, error: Exception) -> None:
        fingerprint = self._error_fingerprint(path)
        key = (str(path), fingerprint, type(error).__name__, str(error))
        with self._state_lock:
            if key in self._reported_errors:
                return
            self._reported_errors.add(key)
            self._errors.append((path, error))
        if self._on_error is not None:
            try:
                self._on_error(path, error)
            except Exception:
                # Error reporting must never terminate the watcher thread.
                pass

    @staticmethod
    def _error_fingerprint(path: Path):
        try:
            info = path.stat()
        except OSError:
            return None
        return (getattr(info, "st_ino", 0), info.st_size, info.st_mtime_ns)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                self._report_error(self._layout.root / "requests", exc)
            self._stop_event.wait(self._poll_interval_seconds)

