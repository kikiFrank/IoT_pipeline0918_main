from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from rtsp_config import load_split_config
from rtsp_supervisor import render, validate


class AdaFaceConfigTest(unittest.TestCase):
    def test_in_process_adaface_configures_cnn_without_a_side_process(self):
        config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
        config["adaface"] = {"enabled": True, "mode": "in_process", "device_id": 1,
                             "slots": "unused"}
        config["osnet"] = {"enabled": False}
        config["tracking"] = {"enabled": "0"}
        validate(config)
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            workers = {spec["name"]: spec for spec in render(config, Path(path))}
        self.assertNotIn("adaface", workers)
        self.assertNotIn("osnet", workers)
        self.assertEqual(workers["cnn"]["adaface_inline"], {
            "AIBOX_ADAFACE_INLINE_MODEL": str(ROOT / "data/models/face/adaface_ir50_w8a16_qcs9075_nhwc.bin"),
            "AIBOX_ADAFACE_INLINE_DEVICE": "1",
            "AIBOX_ADAFACE_INLINE_SAMPLE_MS": "200",
        })

    def test_enabled_snapshot_renders_worker_with_the_14_slot_model(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            workspace = Path(path)
            directory = workspace / "snapshot"
            shutil.copytree(ROOT / "config_snapshots/unified_rtsp", directory)
            entry = directory / "pipeline_unified_rtsp.txt"
            original = entry.read_text(encoding="utf-8")
            without_adaface = re.sub(r"(?m)^\[adaface\][^\[]*", "", original)
            entry.write_text(without_adaface + "\n[adaface]\nenabled=1\n", encoding="utf-8")
            config = load_split_config(entry)
            config["tracking"] = {"enabled": "0"}
            validate(config)
            workers = {spec["name"]: spec for spec in render(config, workspace)}
            self.assertIn("adaface", workers)
            adaface = workers["adaface"]
            self.assertEqual(adaface["argv"], [
                str(ROOT / "build_unified/aibox_adaface_worker"),
                "--model", str(ROOT / "data/models/face/adaface_ir50_w8a16_qcs9075_nhwc.bin"),
                "--slots", "14", "--device", "0",
            ])
            self.assertEqual(adaface["sample_interval_ms"], 200)

    def test_enabled_adaface_rejects_a_different_slot_count(self):
        config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
        config["adaface"] = {"enabled": True, "slots": 13}
        with self.assertRaisesRegex(ValueError, "14"):
            validate(config)

    def test_enabled_adaface_rejects_intervals_outside_the_client_range(self):
        config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
        config["adaface"] = {"enabled": True, "sample_interval_ms": 60_001}
        with self.assertRaisesRegex(ValueError, "sample_interval_ms"):
            validate(config)

    def test_osnet_defaults_render_independently_of_adaface(self):
        config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
        config["adaface"] = {"enabled": False}
        config["osnet"] = {"enabled": True, "device_id": 1, "gallery_ttl_seconds": 300}
        config["tracking"] = {"enabled": "0"}
        validate(config)
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            workers = {spec["name"]: spec for spec in render(config, Path(path))}
        self.assertNotIn("adaface", workers)
        self.assertEqual(workers["osnet"]["argv"], [
            str(ROOT / "build_unified/aibox_osnet_worker"),
            "--model", str(ROOT / "data/models/reid/osnet_w8a16_qcs9075_nhwc.bin"),
            "--slots", "14", "--device", "1",
        ])
        self.assertEqual(workers["osnet"]["policy"]["gallery_ttl_seconds"], 300)


CNN = """
import json, os, time
print(json.dumps([os.getenv(key) for key in ('AIBOX_ADAFACE_SOCKET', 'AIBOX_ADAFACE_SAMPLE_MS',
                                            'AIBOX_ADAFACE_TRACE_RESULTS')]), flush=True)
print("local_sample_output=" + str(os.getenv("AIBOX_LOCAL_SAMPLE_OUTPUT")), flush=True)
print('[PIPELINE_READY] state=PLAYING', flush=True)
for i in range(600):
    print(f'[AGG] camera=cam-001 frame={i} cam_total={i}', flush=True)
    time.sleep(0.1)
"""

ADAFACE = """
import argparse, json, os, socket, time
parser = argparse.ArgumentParser()
for flag in ('socket', 'model', 'slots', 'device'):
    parser.add_argument('--' + flag, required=True)
args = parser.parse_args()
print(json.dumps([os.getenv(key) for key in ('AIBOX_ADAFACE_SOCKET', 'AIBOX_ADAFACE_SAMPLE_MS',
                                            'AIBOX_ADAFACE_TRACE_RESULTS')]), flush=True)
with socket.socket(socket.AF_UNIX) as connection:
    connection.bind(args.socket)
    connection.listen()
    print('[ADAFACE_READY]', flush=True)
    time.sleep(60)
"""


@unittest.skipUnless(sys.platform == "linux", "Run Linux supervisor tests on Linux")
class AdaFaceLifecycleTest(unittest.TestCase):
    @contextmanager
    def run_supervisor(self, run, optional_worker=None, name="adaface", local=False):
        workers = [{"name": "cnn", "expected": ["cam-001"],
                    "argv": [sys.executable, "-c", CNN]}]
        if local:
            workers[0]["tracking"] = {"AIBOX_TRACKS_ENABLED": "1", "AIBOX_LOCAL_SAMPLE_OUTPUT": "1"}
        if optional_worker is not None:
            workers.append({"name": name, "expected": [], "argv": optional_worker,
                            "sample_interval_ms": 750})
        (run / "workers.json").write_text(json.dumps(workers), encoding="utf-8")
        (run / "policy.json").write_text(json.dumps({
            "startup_timeout_seconds": 5, "verify_seconds": 0,
            "cnn_progress_timeout_seconds": 2, "scene_progress_timeout_seconds": 2,
        }), encoding="utf-8")
        environment = {**os.environ, "AIBOX_LOCAL_SAMPLE_OUTPUT": "0" if local else "1",
                       "AIBOX_ADAFACE_SOCKET": "/tmp/stale.sock",
                       "AIBOX_ADAFACE_SAMPLE_MS": "99", "AIBOX_ADAFACE_TRACE_RESULTS": "1"}
        with subprocess.Popen([sys.executable, str(ROOT / "tools/rtsp_supervisor.py"), "--serve", str(run)],
                              env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as supervisor:
            try:
                yield
            finally:
                if supervisor.poll() is None:
                    supervisor.terminate()
                output, _ = supervisor.communicate(timeout=12)
                self.assertEqual(supervisor.returncode, 0, output)

    def wait_for_state(self, run, condition):
        path = run / "state.json"
        deadline = time.monotonic() + 8
        last = {}
        while time.monotonic() < deadline:
            if path.is_file():
                last = json.loads(path.read_text(encoding="utf-8"))
                if condition(last):
                    return last
                if last.get("status") == "failed":
                    break
            time.sleep(0.05)
        self.fail(f"Supervisor did not reach expected state: {last}")

    def test_local_output_cnn_environment_is_from_config(self):
        for local in (False, True):
            with tempfile.TemporaryDirectory() as path:
                run = Path(path)
                with self.run_supervisor(run, local=local):
                    self.wait_for_state(run, lambda current: current["status"] == "ready")
                    expected = "1" if local else "None"
                    self.assertIn("local_sample_output=" + expected, (run / "cnn.log").read_text())

    def test_disabled_run_does_not_inherit_adaface_environment(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            with self.run_supervisor(run):
                state = self.wait_for_state(run, lambda current: current["status"] == "ready")
                self.assertNotIn("adaface", state)
                self.assertEqual(json.loads((run / "cnn.log").read_text().splitlines()[0]), [None, None, None])

    def test_adaface_restart_keeps_the_cnn_pid_and_socket(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            adaface = run / "fake_adaface.py"
            adaface.write_text(f"#!{sys.executable}\n" + ADAFACE, encoding="utf-8")
            adaface.chmod(0o700)
            argv = [str(adaface), "--model", "model.bin", "--slots", "14", "--device", "0"]
            with self.run_supervisor(run, argv):
                first = self.wait_for_state(run, lambda current: current["status"] == "ready"
                                            and current.get("adaface", {}).get("status") == "ready")
                owner = first["adaface"]["owner"]
                cnn = next(worker for worker in first["workers"] if worker != owner)
                socket_path = Path(first["adaface"]["socket"])
                self.assertTrue(socket_path.is_socket())
                self.assertEqual(json.loads((run / "cnn.log").read_text().splitlines()[0]),
                                 [str(socket_path), "750", "1"])
                self.assertEqual(json.loads((run / "adaface.log").read_text().splitlines()[0]), [None, None, None])

                os.kill(owner["pid"], signal.SIGKILL)
                restarted = self.wait_for_state(run, lambda current: current.get("adaface", {}).get("status") == "ready"
                                                and current["adaface"]["owner"] != owner)
                self.assertEqual(restarted["status"], "ready")
                self.assertIn(cnn, restarted["workers"])
                self.assertIn(restarted["adaface"]["owner"], restarted["workers"])
                self.assertNotIn(owner, restarted["workers"])
                self.assertEqual(restarted["adaface"]["socket"], str(socket_path))
                self.assertTrue(socket_path.is_socket())
            self.assertFalse(socket_path.parent.exists())

    def test_missing_optional_binary_does_not_block_cnn_readiness(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            with self.run_supervisor(run, [str(run / "missing-worker")]):
                state = self.wait_for_state(run, lambda current: current["status"] == "ready")
                self.assertEqual(state["adaface"]["status"], "retrying")
                self.assertEqual(len(state["workers"]), 1)

    def test_osnet_restart_keeps_the_cnn_pid(self):
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            executable = run / "fake_osnet.py"
            executable.write_text(f"#!{sys.executable}\n" + ADAFACE.replace("ADAFACE", "OSNET"),
                                  encoding="utf-8")
            executable.chmod(0o700)
            argv = [str(executable), "--model", "model.bin", "--slots", "14", "--device", "0"]
            with self.run_supervisor(run, argv, name="osnet"):
                first = self.wait_for_state(run, lambda current: current["status"] == "ready"
                                            and current.get("osnet", {}).get("status") == "ready")
                owner = first["osnet"]["owner"]
                cnn = next(worker for worker in first["workers"] if worker != owner)
                os.kill(owner["pid"], signal.SIGKILL)
                restarted = self.wait_for_state(run, lambda current:
                    current.get("osnet", {}).get("status") == "ready" and current["osnet"]["owner"] != owner)
                self.assertIn(cnn, restarted["workers"])
                self.assertEqual(restarted["status"], "ready")
                self.assertEqual(first["osnet"]["socket"], restarted["osnet"]["socket"])


if __name__ == "__main__":
    unittest.main()
