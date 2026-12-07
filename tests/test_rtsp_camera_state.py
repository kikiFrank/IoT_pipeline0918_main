import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from rtsp_config import load_split_config
from rtsp_supervisor import Worker, disabled_cameras, runtime_config


class CameraStateTest(unittest.TestCase):
    def test_file_uses_exact_ids_and_is_read_on_each_update(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            state = directory / "disabled-cameras.txt"
            self.assertEqual(disabled_cameras(state), set())
            state.write_text("cam-004\ncam-014-invalid\ncam-002\n", encoding="ascii")
            self.assertEqual(disabled_cameras(state), {"cam-004", "cam-002"})
            state.write_text("", encoding="ascii")
            self.assertEqual(disabled_cameras(state), set())

    def test_only_administratively_disabled_inputs_are_removed_from_health_check(self):
        worker = Worker.__new__(Worker)
        worker.expected = ["cam-001", "cam-002", "cam-002/scene", "cam-003"]
        worker.last = {}
        self.assertEqual(worker.missing(10, {"cam-002"}), ["cam-001", "cam-003"])

    def test_startup_reserves_assigned_disabled_input_and_omits_empty_slot(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "snapshot"
            shutil.copytree(
                ROOT / "config_snapshots" / "unified_rtsp", directory,
                ignore=shutil.ignore_patterns("disabled-cameras.txt", ".streams-sync.lock"),
            )
            entry = directory / "pipeline_unified_rtsp.txt"
            baseline = load_split_config(entry)
            for camera in ("cam-004", "cam-006"):
                stream = directory / "streams" / f"{camera}.txt"
                lines = stream.read_text(encoding="utf-8").splitlines()
                lines = [
                    "enabled=0" if line.startswith("enabled=") else
                    "rtsp_url=" if camera == "cam-006" and line.startswith("rtsp_url=") else line
                    for line in lines
                ]
                stream.write_text("\n".join(lines) + "\n", encoding="utf-8")
            (directory / "disabled-cameras.txt").write_text("cam-004\ncam-006\n", encoding="ascii")
            config = load_split_config(entry)

            self.assertNotIn("cam-004", config["cameras"])
            runtime = runtime_config(config)["cameras"]
            self.assertEqual(list(runtime), [key for key in baseline["cameras"] if key != "cam-006"])
            for binding in ("cnn", "scenes"):
                self.assertEqual(runtime["cam-004"][binding], baseline["cameras"]["cam-004"][binding])


if __name__ == "__main__":
    unittest.main()
