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
    Worker, changed_cameras, disabled_cameras, render, rule_fragment, runtime_config, worker_inputs, worker_ready,
)
from sync_cameras_to_unified_rtsp import plan_updates


class CameraStateTest(unittest.TestCase):
    def scene_snapshot(self):
        # The optional shared-frame scene worker needs a canonical group size.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / "snapshot"
        shutil.copytree(ROOT / "config_snapshots/unified_rtsp", folder,
                        ignore=shutil.ignore_patterns("disabled-cameras.txt", ".streams-sync.lock", ".pipeline-config-version"))
        entry = folder / "pipeline_unified_rtsp.txt"
        text = entry.read_text(encoding="utf-8").replace("caps_mode=mixed_raw", "caps_mode=canonical_raw")
        before, after = text.split("[siglip2]")
        entry.write_text(before + "[siglip2]" + after.replace("enabled=0", "enabled=1", 1),
                         encoding="utf-8")
        return entry

    def test_unified_camera_sync_keeps_all_twelve_on_ppe_and_three_scene_cameras(self):
        entry = ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt"
        config = load_split_config(entry)
        cameras = [{"camera_id": key, "name": key, "rtsp_url": row["source"], "enabled": True}
                   for key, row in config["cameras"].items()]
        scene_cameras = [key for key, row in config["slot_profiles"].items() if row.get("scenes")]
        self.assertEqual(sorted(scene_cameras), ["cam-004", "cam-008", "cam-011"])
        for mapping in (None, {key: key for key in config["cameras"]}):
            with self.subTest(mapping=mapping):
                _, groups, changes = plan_updates(entry, config, cameras, {}, mapping)
                self.assertEqual(sorted(groups["scene"]), sorted(scene_cameras))
                self.assertEqual(len(groups["ppe"]), 9)
                self.assertNotIn("light", groups)
                self.assertNotIn("human", groups)
                for camera in cameras:
                    record = changes[Path("streams") / f"{camera['camera_id']}.txt"]
                    self.assertIn("algorithm=ppe_gesture1121", record)
                    self.assertIn(f"rtsp_url={camera['rtsp_url']}", record)

    def test_scene_export_requires_fixed_contract_in_both_modes(self):
        from rtsp_supervisor import validate
        for mode in ("mixed_raw", "canonical_raw"):
            config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
            mux = config["cnn"]["settings"]["timemux"]
            mux["caps_mode"] = mode
            validate(config)
            mux.pop("group_caps")
            with self.assertRaisesRegex(ValueError, "group_caps"):
                validate(config)

    def test_mixed_snapshot_retains_native_decode_caps(self):
        config = load_split_config(ROOT / "config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
        config["cnn"]["settings"]["timemux"].update(caps_mode="mixed_raw", max_group_size="12")
        config["cnn"]["settings"]["timemux"].pop("group_caps", None)
        config["siglip2"] = {"enabled": "0", "scenes": {}}
        for row in config["cameras"].values():
            row.pop("scenes", None)
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            run = Path(path)
            render(config, run)
            native = run / "config"
            mux = read_sections(native / "pipeline.txt")["timemux"]
            self.assertEqual(mux["caps_mode"], "mixed_raw")
            self.assertEqual(mux["max_group_size"], "12")
            self.assertNotIn("group_caps", mux)
            for cam in config["cameras"]:
                stream = read_sections(native / f"{cam}.txt")
                self.assertEqual(stream["decode"]["output_caps"], "video/x-raw,format=NV12")

    def test_unified_txt_renders_twelve_cnn_cameras_with_group_htp_assignment(self):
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
            self.assertEqual(snapshot["timemux"]["max_group_size"], "6")
            self.assertEqual(len(workers["cnn"]["expected"]), 12)
            self.assertEqual(snapshot["timemux"]["caps_mode"], "mixed_raw")
            for slot in ("004", "008", "011"):
                scene = json.loads((native / f"cam-{slot}.json").read_text(encoding="utf-8"))
                self.assertEqual(scene["frame_caps"], snapshot["timemux"]["group_caps"])
                self.assertIn("frame_socket", scene)
            self.assertEqual(snapshot["face"]["save_crops"], "0")
            self.assertEqual([worker["name"] for worker in specs], ["cnn", "siglip2"])
            self.assertNotIn("adaface_inline", workers["cnn"])
            self.assertNotIn("AIBOX_LOCAL_SAMPLE_OUTPUT", workers["cnn"]["tracking"])
            for camera_id in workers["cnn"]["expected"]:
                stream = read_sections(native / f"{camera_id}.txt")
                self.assertEqual(stream["inference"]["algorithm"], "ppe_gesture1121")
                self.assertEqual(config["slot_profiles"][camera_id]["cnn"], "ppe")
            self.assertFalse((native / "human-model.txt").exists())
            for name, htp in (("ppe", "1"), ("light", "0")):
                self.assertEqual(read_sections(native / f"{name}-model.txt")["model"]["htp_device_id"], htp)
            cnn_args = workers["cnn"]["argv"]
            self.assertNotIn("--siglip2-scenes", cnn_args)
            model = read_sections(native / "face-model.txt")["model"]
            self.assertIn("face-model.txt", snapshot["models"]["include"])
            self.assertEqual(model["model_id"], snapshot["face"]["model_id"])
            self.assertNotIn("htp_device_id", model)
            exe_dir = (ROOT / config["runtime"]["cnn_binary"]).parent
            face_config = (exe_dir / model["config_path"]).resolve()
            face = json.loads(face_config.read_text(encoding="utf-8"))
            self.assertEqual(face["conf_threshold"], 0.30)
            self.assertEqual(face["max_faces"], 50)
            model_path = (exe_dir / model["model_path"]).resolve()
            self.assertEqual(model_path, (face_config.parent / face["scrfd_model"]).resolve())
            self.assertTrue(model_path.is_file())

    def test_optional_siglip2_uses_canonical_frames(self):
        import json

        config = load_split_config(self.scene_snapshot())
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as path:
            run = Path(path)
            workers = {w["name"]: w for w in render(config, run)}
            native = run / "config"
            cnn_args = workers["cnn"]["argv"]
            self.assertNotIn("--siglip2-scenes", cnn_args)
            scene_worker = workers["siglip2"]
            self.assertEqual(Path(scene_worker["argv"][0]).name, "aibox_siglip_scene")
            self.assertCountEqual(scene_worker["expected"], [
                "cam-004/aisle_cart_obstruction", "cam-004/aisle_box_obstruction",
                "cam-008/workstation_organization", "cam-011/material_obstruction"])
            scenes = json.loads(Path(scene_worker["argv"][1]).read_text(encoding="utf-8"))
            self.assertEqual(len(scenes["camera_configs"]), 3)
            for name in scenes["camera_configs"]:
                camera = json.loads((native / name).read_text(encoding="utf-8"))
                self.assertEqual(camera["htp_device_id"], 1)
                socket = (native / camera["frame_socket"]).resolve()
                self.assertEqual(socket, run / f"{camera['camera_id']}.shm")
                self.assertIn(str(socket), cnn_args)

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
        entry = self.scene_snapshot()
        directory = entry.parent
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
        entry = self.scene_snapshot()
        directory = entry.parent
        self.assertIsNone(load_committed_config(entry))
        (directory / ".streams-sync.lock").touch()
        (directory / "disabled-cameras.txt").write_text("cam-004\n", encoding="ascii")
        (directory / ".pipeline-config-version").write_text("version-1\n", encoding="ascii")
        version, config = load_committed_config(entry)
        self.assertEqual(version, "version-1")
        self.assertEqual(config["committed_disabled"], {"cam-004"})
        full = rule_fragment({**config, "cameras": {}}, all_slots=True)
        self.assertEqual(full.count("camera_id"), 4)
        self.assertNotIn('camera_id = "cam-007"', full)
        self.assertIn('camera_id = "cam-008"', full)


    def test_changed_input_stays_disabled_until_reload(self):
        with tempfile.TemporaryDirectory() as path:
            state = Path(path) / "disabled-cameras.txt"
            versions = state.with_name("camera-input-versions.txt")
            versions.write_text("cam-001 old\ncam-002 steady\n", encoding="ascii")
            loaded = {"cam-001": "old", "cam-002": "steady"}
            self.assertEqual(changed_cameras(state, loaded), set())
            versions.write_text("cam-001 replacement\ncam-002 steady\n", encoding="ascii")
            self.assertEqual(changed_cameras(state, loaded), {"cam-001"})
            loaded["cam-001"] = "replacement"
            self.assertEqual(changed_cameras(state, loaded), set())


if __name__ == "__main__":
    unittest.main()
