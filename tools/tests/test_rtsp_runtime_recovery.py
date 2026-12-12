import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import rtsp_supervisor as supervisor


FAKE_WORKER = """
import sys
import time
if sys.argv[1] == 'fail':
    raise SystemExit(7)
print('[PIPELINE_READY] state=PLAYING', flush=True)
for frame in range(1, 120):
    print(f'[AGG] camera=cam-001 frame={frame} cam_total={frame}', flush=True)
    time.sleep(0.25)
"""

START_FIXTURE = """
import sys
from pathlib import Path
import rtsp_supervisor as supervisor

root = Path(sys.argv[1])
supervisor.ROOT = root
supervisor.ownership_directory = lambda: root / 'control'
supervisor.preflight = lambda config: None
supervisor.render = lambda config, run: [{
    'name': 'cnn', 'expected': ['cam-001'],
    'argv': [sys.executable, str(root / 'worker.py'), 'healthy']
}]
config = {'runtime': {
    'state_dir': sys.argv[2], 'nats_url': 'nats://127.0.0.1:4222',
    'plugin_dir': 'plugins', 'ml_modules_dir': 'plugins',
    'startup_timeout_seconds': 4, 'cnn_progress_timeout_seconds': 2,
    'scene_progress_timeout_seconds': 2,
}, 'cameras': {}}
try:
    if sys.argv[3] == 'stop':
        raise SystemExit(supervisor.stop(config))
    if sys.argv[3] == 'foreground':
        raise SystemExit(supervisor.start(config, 0, foreground=True))
    raise SystemExit(supervisor.start(config, 1 if sys.argv[3] == 'verify' else 0))
except RuntimeError as error:
    raise SystemExit(str(error))
"""


class ProgressTest(unittest.TestCase):
    def test_an_older_report_does_not_refresh_progress(self):
        worker = supervisor.Worker.__new__(supervisor.Worker)
        worker.expected = {"cam-001", "cam-001/scene"}
        worker.total, worker.last, worker.positions, worker.recovering = {}, {}, {}, {}
        with patch.object(supervisor.time, "monotonic", side_effect=[40, 41, 42, 43, 44, 45]):
            worker.record("cam-001", 9)
            worker.record("cam-001/scene", ("generation-a", 8), position=2000)
            worker.record("cam-001/scene", ("generation-b", 1), position=4000)
            worker.record("cam-001", 8)
            worker.record("cam-001/scene", ("generation-a", 9), position=3000)
            worker.record("cam-001/scene", ("generation-b", 1), position=4000)
        self.assertEqual(worker.total, {"cam-001": 9, "cam-001/scene": ("generation-b", 1)})
        self.assertEqual(worker.last, {"cam-001": 40, "cam-001/scene": 42})

    def test_a_stalled_input_is_reported_independently(self):
        worker = supervisor.Worker.__new__(supervisor.Worker)
        worker.expected = ["cam-001", "cam-002"]
        worker.last = {"cam-001": 89, "cam-002": 94}
        with patch.object(supervisor.time, "monotonic", return_value=100):
            self.assertEqual(worker.missing(10), ["cam-001"])
            self.assertEqual(worker.missing(10, {"cam-001"}), [])

    def test_recovery_requires_two_fresh_progress_reports(self):
        worker = supervisor.Worker.__new__(supervisor.Worker)
        worker.expected = ["cam-001", "cam-002"]
        worker.total = {"cam-001": 7, "cam-002": 14}
        worker.positions = dict(worker.total)
        worker.last = {"cam-001": 89, "cam-002": 94}
        worker.recovering = {}
        with patch.object(supervisor.time, "monotonic", return_value=100):
            self.assertEqual(worker.missing(10, confirm_recovery=True), ["cam-001"])
            worker.record("cam-001", 8)
            worker.record("cam-001", 8)
            self.assertEqual(worker.missing(10, confirm_recovery=True), ["cam-001"])
            worker.record("cam-001", 9)
            self.assertEqual(worker.missing(10, confirm_recovery=True), [])

    def test_worker_log_retains_a_bounded_tail_and_can_continue_appending(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = supervisor.Worker.__new__(supervisor.Worker)
            worker.log = Path(directory) / "cnn.log"
            worker.log_compaction_available = True
            with worker.log.open("ab") as output:
                block_size = os.fstatvfs(output.fileno()).f_frsize
                output.write(b"x" * (2 * block_size - 1) + b"\nold line\nrecent line\n")
                output.flush()
                worker.offset = output.tell()
                output.write(b"[RTSP_INPUT_QUARANTINED] camera=cam-001\nunread ")
                output.flush()
                run = subprocess.run

                def append_during_rotation(*args, **kwargs):
                    output.write(b"partial ")
                    output.flush()
                    return run(*args, **kwargs)

                with (patch.object(supervisor, "WORKER_LOG_TAIL", 16),
                      patch.object(supervisor.subprocess, "run", side_effect=append_during_rotation)):
                    worker.keep_log_tail()
                output.write(b"line\n")
                output.flush()
            self.assertTrue(worker.log_compaction_available)
            self.assertEqual(worker.offset, len(b"old line\nrecent line\n"))
            self.assertEqual(worker.log.read_bytes()[worker.offset:],
                             b"[RTSP_INPUT_QUARANTINED] camera=cam-001\nunread partial line\n")
            self.assertEqual(worker.log.with_suffix(".previous.log").read_bytes(), b"recent line\n")

    def test_failed_log_compaction_keeps_active_bytes_and_read_cursor(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = supervisor.Worker.__new__(supervisor.Worker)
            worker.name = "cnn"
            worker.log = Path(directory) / "cnn.log"
            worker.log_compaction_available = True
            worker.log.touch()
            block = os.statvfs(worker.log).f_frsize
            consumed = b"x" * (block * 2 - 1) + b"\n"
            data = consumed + b"[RTSP_INPUT_QUARANTINED] camera=cam-001\n"
            worker.log.write_bytes(data)
            worker.offset = len(consumed)
            errors = io.StringIO()
            with (patch.object(supervisor.subprocess, "run", side_effect=OSError("unavailable")),
                  contextlib.redirect_stderr(errors)):
                worker.keep_log_tail()
            self.assertFalse(worker.log_compaction_available)
            self.assertEqual(worker.offset, len(consumed))
            self.assertEqual(worker.log.read_bytes(), data)
            self.assertIn("log compaction unavailable", errors.getvalue())

    def test_run_retention_only_prunes_supervisor_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(4):
                path = root / f"run-0000000{index}"
                path.mkdir()
                os.utime(path, (100 + index, 100 + index))
            (root / "run-operator-notes").mkdir()
            supervisor.prune_previous_runs(root)
            self.assertEqual({path.name for path in root.iterdir()},
                             {"run-00000002", "run-00000003", "run-operator-notes"})


@unittest.skipUnless(sys.platform.startswith("linux"), "uses Linux process ownership")
class ProcessLifecycleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.worker = self.root / "worker.py"
        self.worker.write_text(FAKE_WORKER, encoding="utf-8")
        self.fixture = self.root / "launch.py"
        self.fixture.write_text(START_FIXTURE, encoding="utf-8")
        self.environment = {**os.environ, "PYTHONPATH": str(TOOLS)}
        self.addCleanup(self.stop_fixture_processes)

    def stop_fixture_processes(self):
        owners = []
        for path in self.root.glob("*/run-*/state.json"):
            state = supervisor.load_json(path)
            owners.extend([state.get("owner"), *state.get("workers", [])])
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for owner in filter(None, owners):
                supervisor.signal_owned(owner, signum)
            deadline = time.monotonic() + 2
            while any(supervisor.alive(owner) for owner in owners) and time.monotonic() < deadline:
                time.sleep(0.05)

    def command(self, directory, action):
        return [
            sys.executable, "-B", str(self.fixture), str(self.root), directory, action,
        ]

    def invoke(self, directory, action="start"):
        return subprocess.run(
            self.command(directory, action), env=self.environment, capture_output=True,
            text=True, timeout=12,
        )

    def require_start(self):
        started = self.invoke("left")
        self.assertEqual(started.returncode, 0, started.stderr)
        run, = (self.root / "left").glob("run-*")
        return run

    def test_early_worker_exit_is_a_supervisor_failure(self):
        run = self.root / "case" / "run-worker-failure"
        run.mkdir(parents=True)
        supervisor.write_json(run / "workers.json", [{
            "name": "cnn", "expected": ["cam-001"],
            "argv": [sys.executable, str(self.worker), "fail"],
        }])
        supervisor.write_json(run / "policy.json", {
            "startup_timeout_seconds": 4, "cnn_progress_timeout_seconds": 2,
            "scene_progress_timeout_seconds": 2, "verify_seconds": 0,
        })
        result = subprocess.run(
            [sys.executable, "-B", str(TOOLS / "rtsp_supervisor.py"), "--serve", str(run)],
            capture_output=True, text=True, timeout=8,
        )
        self.assertEqual(supervisor.snapshot(run)["status"], "failed")
        self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_manual_owner_blocks_entry_with_another_state_directory(self):
        run = self.require_start()
        duplicate = self.invoke("right")
        self.assertNotEqual(duplicate.returncode, 0, duplicate.stdout)
        self.assertIn("Existing owned run", duplicate.stderr)
        self.assertTrue(supervisor.alive(supervisor.snapshot(run)["owner"]))
        self.assertFalse(list((self.root / "right").glob("run-*")))

    def test_foreground_entry_keeps_the_live_manual_owner(self):
        run = self.require_start()
        duplicate = self.invoke("right", "foreground")
        self.assertNotEqual(duplicate.returncode, 0, duplicate.stdout)
        self.assertIn("Existing owned run", duplicate.stderr)
        self.assertTrue(supervisor.alive(supervisor.snapshot(run)["owner"]))

    def test_verification_does_not_replace_a_live_owner(self):
        run = self.require_start()
        duplicate = self.invoke("right", "verify")
        self.assertIn("Existing owned run", duplicate.stderr)
        self.assertTrue(supervisor.alive(supervisor.snapshot(run)["owner"]))

    def test_missing_markers_do_not_allow_a_second_owner(self):
        run = self.require_start()
        for directory in ("left", "control"):
            (self.root / directory / "current.json").unlink(missing_ok=True)
        duplicate = self.invoke("right")
        self.assertNotEqual(duplicate.returncode, 0, duplicate.stdout)
        self.assertIn("Existing owned run", duplicate.stderr)
        self.assertTrue(supervisor.alive(supervisor.snapshot(run)["owner"]))

    def test_stop_can_locate_an_owner_started_from_another_configuration(self):
        run = self.require_start()
        stopped = self.invoke("right", "stop")
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        final = supervisor.snapshot(run)
        self.assertEqual(final["status"], "stopped")
        self.assertFalse(supervisor.alive(final["owner"]))
        self.assertFalse(any(supervisor.alive(item) for item in final["workers"]))

    def test_foreground_pid_tracks_owner_until_graceful_stop(self):
        with subprocess.Popen(
            self.command("left", "foreground"), env=self.environment,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as running:
            try:
                def ready():
                    for run in (self.root / "left").glob("run-*"):
                        state = supervisor.snapshot(run)
                        if state.get("status") == "ready":
                            return run, state

                run, state = supervisor.wait_until(ready, 8, "Foreground process not ready")
                self.assertEqual(state["owner"]["pid"], running.pid)
                duplicate = self.invoke("right")
                self.assertIn("Existing owned run", duplicate.stderr)
                running.terminate()
                self.assertEqual(running.wait(timeout=8), 0)
                self.assertEqual(supervisor.snapshot(run)["status"], "stopped")
                self.assertFalse(any(supervisor.alive(item) for item in state["workers"]))
            finally:
                if running.poll() is None:
                    running.kill()

    def test_worker_hold_prevents_duplicate_after_supervisor_is_killed(self):
        run = self.require_start()
        state = supervisor.snapshot(run)
        supervisor.signal_owned(state["owner"], signal.SIGKILL)
        supervisor.wait_until(lambda: not supervisor.alive(state["owner"]), 4, "Owner survived SIGKILL")
        self.assertTrue(any(supervisor.alive(item) for item in state["workers"]))
        duplicate = self.invoke("right")
        self.assertIn("Existing owned run", duplicate.stderr)
        self.assertEqual(self.invoke("right", "stop").returncode, 0)
        self.assertFalse(any(supervisor.alive(item) for item in state["workers"]))
        self.assertEqual(self.invoke("right").returncode, 0)


if __name__ == "__main__":
    unittest.main()
