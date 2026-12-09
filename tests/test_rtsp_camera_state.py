import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from rtsp_config import load_committed_config, load_split_config, read_sections
from rtsp_supervisor import (
    Worker, disabled_cameras, render, rule_fragment, runtime_config, worker_inputs, worker_ready,
)


class CameraStateTest(unittest.TestCase):
    def test_unified_face_is_rendered_for_all_cnn_cameras(self):
        import json

        entry = ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt"
        config = load_split_config(entry)
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            run = Path(path)
            specs = render(config, run)
            workers = {worker["name"]: worker for worker in specs}
            native = run / "config"
            snapshot = read_sections(native / "pipeline.txt")
            self.assertEqual(snapshot["face"]["enabled"], "1")
            self.assertEqual(snapshot["face"]["draw"], "blur")
            self.assertEqual(len(workers["cnn"]["expected"]), 12)
            self.assertEqual([worker["name"] for worker in specs], ["cnn", "siglip2"])
            cnn_args = workers["cnn"]["argv"]
            self.assertNotIn("--siglip2-scenes", cnn_args)
            scene_worker = workers["siglip2"]
            self.assertEqual(Path(scene_worker["argv"][0]).name, "aibox_siglip_scene")
            self.assertEqual(len(scene_worker["expected"]), 5)
            scenes = json.loads(Path(scene_worker["argv"][1]).read_text(encoding="utf-8"))
            for name in scenes["camera_configs"]:
                camera = json.loads((native / name).read_text(encoding="utf-8"))
                socket = (native / camera["frame_socket"]).resolve()
                self.assertEqual(socket, run / f"{camera['camera_id']}.shm")
                self.assertIn(str(socket), cnn_args)
            model = read_sections(native / "face-model.txt")["model"]
            self.assertIn("face-model.txt", snapshot["models"]["include"])
            self.assertEqual(model["model_id"], snapshot["face"]["model_id"])
            exe_dir = (ROOT / config["runtime"]["cnn_binary"]).parent
            face_config = (exe_dir / model["config_path"]).resolve()
            face = json.loads(face_config.read_text(encoding="utf-8"))
            self.assertEqual(face["conf_threshold"], 0.30)
            self.assertEqual(face["max_faces"], 50)
            model_path = (exe_dir / model["model_path"]).resolve()
            self.assertEqual(model_path, (face_config.parent / face["scrfd_model"]).resolve())
            self.assertTrue(model_path.is_file())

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

    def test_unseen_input_is_stalled_during_first_seconds_after_boot(self):
        worker = Worker.__new__(Worker)
        worker.expected = ["cam-001"]
        worker.last = {}
        with patch("rtsp_supervisor.time.monotonic", return_value=2):
            self.assertEqual(worker.missing(20), ["cam-001"])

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

    def test_service_readiness_ignores_missing_scene_frames(self):
        worker = Worker.__new__(Worker)
        worker.name = "siglip2"
        worker.ready = True
        worker.expected = ["cam-004/scene"]
        worker.last = {}
        policy = {"startup_timeout_seconds": 100, "verify_seconds": 0, "foreground": True}
        self.assertTrue(worker_ready(worker, policy, set()))
        self.assertFalse(worker_ready(worker, {**policy, "verify_seconds": 1}, set()))
        self.assertFalse(worker_ready(worker, {**policy, "foreground": False}, set()))

    def test_worker_inputs_distinguish_source_edits_from_enable_state(self):
        from copy import deepcopy

        entry = ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt"
        config = load_split_config(entry)
        updated = deepcopy(config)
        camera = updated["cameras"]["cam-004"]
        camera["stream"].update(enabled="0", name="Changed display name")
        self.assertEqual(worker_inputs(config), worker_inputs(updated))
        camera["source"] = "rtsp://localhost/new"
        self.assertNotEqual(worker_inputs(config), worker_inputs(updated))

    def test_uncommitted_snapshot_waits_and_fixed_rules_cover_empty_registry(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "snapshot"
            shutil.copytree(
                ROOT / "config_snapshots" / "unified_rtsp", directory,
                ignore=shutil.ignore_patterns(".pipeline-config-version", ".streams-sync.lock"),
            )
            entry = directory / "pipeline_unified_rtsp.txt"
            self.assertIsNone(load_committed_config(entry))
            (directory / ".streams-sync.lock").touch()
            (directory / "disabled-cameras.txt").write_text("cam-004\n", encoding="ascii")
            (directory / ".pipeline-config-version").write_text("version-1\n", encoding="ascii")
            version, config = load_committed_config(entry)
            self.assertEqual(version, "version-1")
            self.assertEqual(config["committed_disabled"], {"cam-004"})
            full = rule_fragment({**config, "cameras": {}}, all_slots=True)
            self.assertEqual(full.count("camera_id"), 5)
            self.assertIn('camera_id = "cam-008"', full)


if __name__ == "__main__":
    unittest.main()
