import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rtsp_supervisor as supervisor
from rtsp_config import load_split_config, read_sections


class TrackingConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        directory = self.run / "snapshot"
        shutil.copytree(ROOT / "config_snapshots/unified_rtsp", directory)
        self.entry = directory / "pipeline_unified_rtsp.txt"

    def configure(self, **sections):
        text = self.entry.read_text(encoding="utf-8")
        for section, settings in sections.items():
            for key, value in settings.items():
                pattern = rf"(?m)(^\[{section}\]\n(?:[^\[\n].*\n)*?^{key}=)[^\n]*"
                text, changed = re.subn(pattern, lambda match: match[1] + str(value), text)
                self.assertEqual(changed, 1, f"{section}.{key}")
        self.entry.write_text(text, encoding="utf-8")
        return load_split_config(self.entry)

    def include_mot17(self):
        text = self.entry.read_text(encoding="utf-8")
        for folder in ("algorithms", "models"):
            header = f"[{folder}]\n"
            text = text.replace(header, header + f"include={folder}/human.txt\n")
        self.entry.write_text(text, encoding="utf-8")

    def test_face_crop_storage_is_opt_in_independent_of_tracking(self):
        for tracking in (0, 1):
            config = self.configure(tracking={"enabled": tracking})
            face = config["cnn"]["settings"]["face"]
            for value in (None, "0", "1"):
                with self.subTest(tracking=tracking, save_crops=value):
                    if value is None:
                        face.pop("save_crops")
                    else:
                        face["save_crops"] = value
                    supervisor.validate(config)
                    self.assertEqual(supervisor.worker_settings(config)["face_save_crops"], value or "0")
                    run = self.run / f"save-{tracking}-{value}"
                    run.mkdir()
                    supervisor.render(config, run)
                    rendered = read_sections(run / "config/pipeline.txt")["face"]
                    self.assertEqual(rendered.get("save_crops", "0"), value or "0")
            face["save_crops"] = "yes"
            with self.assertRaisesRegex(ValueError, "save_crops"):
                supervisor.validate(config)

    def test_mixed_group_limits_and_required_metadata(self):
        config = self.configure(siglip2={"enabled": 0}, timemux={"caps_mode": "mixed_raw"})
        mux = config["cnn"]["settings"]["timemux"]
        for size in ("1", "7", "8", "9", "16"):
            mux["max_group_size"] = size
            supervisor.validate(config)
        for size in ("0", "-1", "17", "7.5", "invalid"):
            mux["max_group_size"] = size
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "max_group_size"):
                supervisor.validate(config)
        mux.update(max_group_size="6", attach_meta="0")
        with self.assertRaisesRegex(ValueError, "attach_meta"):
            supervisor.validate(config)

    def test_mixed_full_frame_detectors_and_serial_light(self):
        self.include_mot17()
        config = self.configure(light={"enabled": 1}, siglip2={"enabled": 0},
                                timemux={"caps_mode": "mixed_raw", "max_group_size": 7})
        config["cameras"]["cam-003"]["cnn"] = "human"
        config["cameras"]["cam-001"]["cnn"] = "ppe"
        config["cameras"]["cam-002"]["cnn"] = "light"
        supervisor.validate(config)
        supervisor.render(config, self.run)
        native = self.run / "config"
        mux = read_sections(native / "pipeline.txt")["timemux"]
        self.assertEqual((mux["caps_mode"], mux["max_group_size"]), ("mixed_raw", "7"))
        for name, converter in (("human", "aiboxmot17converter"), ("ppe", "qtimlvconverter"),
                                ("light", "qtimlvconverter")):
            stage = read_sections(native / f"{name}-algorithm.txt")
            self.assertEqual(stage["stage.1.pipeline"]["converter"], converter)
            self.assertEqual(stage["stage.1"]["input_source"], "frame")
            self.assertEqual(stage["stage.1"]["input_crop"], "full")
        ppe = read_sections(native / "ppe-algorithm.txt")
        self.assertEqual(ppe["algorithm"]["type"], "serial")
        self.assertEqual(ppe["stage.2"]["input_source"], "stage:ppe_detect")
        self.assertEqual(ppe["stage.2"]["input_crop"], "full")
        self.assertEqual(ppe["stage.2.pipeline"], read_sections(native / "light-algorithm.txt")["stage.1.pipeline"])
        for camera in config["cameras"]:
            self.assertEqual(read_sections(native / f"{camera}.txt")["decode"]["output_caps"],
                             "video/x-raw,format=NV12")

    def test_ground_requires_exact_sources(self):
        config = load_split_config(self.entry)
        config["osnet"]["ground_profile"] = "wildtrack"
        config["cameras"] = {f"cam-{i:03}": {"source": f"rtsp://192.168.50.59:8554/cam{i}"}
                             for i in range(1, 8)}
        self.assertEqual(len(supervisor.ground_cameras(config).splitlines()), 7)
        config["cameras"]["cam-002"]["source"] = "rtsp://localhost/other"
        self.assertFalse(supervisor.ground_cameras(config))
        config["osnet"]["ground_profile"] = "../invalid"
        with self.assertRaises(ValueError):
            supervisor.ground_cameras(config)

    def test_tracking_once_per_cnn_and_no_disabled_models(self):
        original = load_split_config(self.entry)
        config = self.configure(
            light={"enabled": 0}, siglip2={"enabled": 0}, osnet={"enabled": 1}, adaface={"enabled": 1},
            tracking={"enabled": 1, "local_sample_output": 0, "face_cameras": "cam-005",
                      "body_cameras": "cam-005, cam-001"})
        config["cameras"]["cam-005"]["cnn"] = "ppe"
        supervisor.validate(config)
        workers = {item["name"]: item for item in supervisor.render(config, self.run)}
        self.assertEqual(set(workers), {"cnn", "osnet"})
        self.assertEqual(workers["cnn"]["expected"], list(original["cameras"]))
        self.assertEqual(len(workers["cnn"]["expected"]), 12)
        self.assertEqual(workers["cnn"]["tracking"], {
            "AIBOX_TRACKS_ENABLED": "1", "AIBOX_FACE_CAMERAS": "cam-005",
            "AIBOX_BODY_CAMERAS": "cam-005,cam-001", "AIBOX_TRACKER_FPS": "8",
            "AIBOX_EDIFFIQA_MODEL": str((ROOT / "data/models/face" / supervisor.FIQA_BIN).resolve()),
            "AIBOX_TRACK_METADATA_HISTORY": "30", "AIBOX_TRACK_CONFIRM_OBSERVATIONS": "5",
            "AIBOX_TRACK_RECONNECT_MS": "3000", "AIBOX_TRACK_FACE_CAMERA_MS": "200",
            "AIBOX_TRACK_FACE_TRACK_MS": "300", "AIBOX_TRACK_FACE_MIN_HEIGHT": "40",
            "AIBOX_TRACK_FACE_MIN_CONFIDENCE": "0.5", "AIBOX_TRACK_FACE_SIDE_EYE_RATIO": "0.1",
            "AIBOX_TRACK_FACE_FRONT_EYE_RATIO": "0.18",
        })
        policy = workers["osnet"]["policy"]
        self.assertEqual((policy["gallery_capacity"], policy["gallery_ttl_seconds"]), (4096, 600))
        self.assertEqual((policy["similarity"], policy["new_person_ceiling"]), (0.70, 0.66))
        self.assertEqual((policy["margin"], policy["reconnect_margin"]), (0.02, 0.06))
        self.assertEqual((policy["adaptive_sampling"], policy["evidence_policy"]), (1, 1))
        self.assertEqual((policy["max_embeddings_per_identity"], policy["embedding_history"]), (20, 32))
        self.assertNotIn("tracking", workers["osnet"])
        self.assertIn("adaface_inline", workers["cnn"])
        self.assertNotIn("--scene-frame-socket", workers["cnn"]["argv"])
        native = self.run / "config"
        self.assertFalse((native / "light-model.txt").exists())
        self.assertEqual(read_sections(native / "ppe-algorithm.txt")["algorithm"]["type"], "single")
        self.assertEqual(read_sections(native / "pipeline.txt")["timemux"], original["cnn"]["settings"]["timemux"])
        self.assertEqual(supervisor.rule_fragment(config, all_slots=True), "")
        self.assertNotIn("scenes", read_sections(native / "cam-004.txt")["inference"])
        self.assertNotEqual(supervisor.worker_settings(original), supervisor.worker_settings(config))

    def test_missing_disabled_includes_and_binaries_are_not_required(self):
        for name in ("models/light.txt", "algorithms/light.txt", "models/siglip2.txt"):
            (self.entry.parent / name).unlink()
        config = self.configure(light={"enabled": 0}, siglip2={"enabled": 0})
        with patch.object(Path, "exists", autospec=True, side_effect=lambda p: (
                "siglip" not in str(p).lower() and "light" not in str(p).lower())), \
                patch("rtsp_supervisor.socket.create_connection"), patch("rtsp_supervisor.socket.socket"):
            supervisor.preflight(config)

    def test_renamed_model_cannot_replace_bgr(self):
        model = self.run / supervisor.FIQA_BIN
        model.write_bytes(b"unexpected model with identical name")
        config = self.configure(adaface={"enabled": 1}, tracking={"enabled": 1, "face_cameras": "cam-001",
                                          "ediffiqa_model": model.as_posix()})
        with self.assertRaisesRegex(ValueError, "BGR model SHA-256 mismatch"):
            supervisor.preflight(config)

    def test_local_face_and_reid_keep_existing_scene_workers(self):
        ids = ",".join(sorted(load_split_config(self.entry)["cameras"]))
        config = self.configure(siglip2={"enabled": 1}, timemux={"caps_mode": "canonical_raw"},
                                adaface={"enabled": 1}, osnet={"enabled": 1},
                                tracking={"enabled": 1, "local_sample_output": 1,
                                          "face_cameras": ids, "body_cameras": ids})
        supervisor.validate(config)
        cameras = ",".join(sorted(config["cameras"]))
        workers = {s["name"]: s for s in supervisor.render(config, self.run)}
        self.assertEqual(set(workers), {"cnn", "osnet", "siglip2"})
        cnn = workers["cnn"]
        self.assertIn("adaface_inline", cnn)
        self.assertEqual(cnn["tracking"]["AIBOX_LOCAL_SAMPLE_OUTPUT"], "1")
        self.assertIn("AIBOX_EDIFFIQA_MODEL", cnn["tracking"])
        self.assertEqual(cnn["tracking"]["AIBOX_FACE_CAMERAS"], cameras)
        self.assertEqual(cnn["tracking"]["AIBOX_BODY_CAMERAS"], cameras)

    def test_empty_lists_do_not_start_any_embedding_model(self):
        config = self.configure(siglip2={"enabled": 1}, timemux={"caps_mode": "canonical_raw"},
                                tracking={"enabled": 1, "fps": 6, "face_cameras": "",
                                          "body_cameras": ""}, osnet={"enabled": 1})
        supervisor.validate(config)
        workers = {spec["name"]: spec for spec in supervisor.render(config, self.run)}
        self.assertEqual(set(workers), {"cnn", "siglip2"})
        self.assertNotIn("adaface_inline", workers["cnn"])
        self.assertNotIn("AIBOX_EDIFFIQA_MODEL", workers["cnn"]["tracking"])
        self.assertEqual(workers["cnn"]["tracking"]["AIBOX_TRACKER_FPS"], "6")
        self.assertEqual(len(json.loads((self.run / "config/siglip2.json").read_text())["camera_configs"]), 3)

    def test_local_output_requires_tracking_and_is_opt_in(self):
        config = self.configure(tracking={"enabled": 0, "local_sample_output": 0})
        self.assertNotIn("AIBOX_LOCAL_SAMPLE_OUTPUT", supervisor.tracking_environment(config))
        config["tracking"]["local_sample_output"] = "1"
        with self.assertRaisesRegex(ValueError, "requires enabled tracking"):
            supervisor.tracking_environment(config)
        config["tracking"]["enabled"] = "1"
        self.assertEqual(supervisor.tracking_environment(config)["AIBOX_LOCAL_SAMPLE_OUTPUT"], "1")
        config["tracking"]["local_sample_output"] = "0"
        self.assertNotIn("AIBOX_LOCAL_SAMPLE_OUTPUT", supervisor.tracking_environment(config))
        config["tracking"]["local_sample_output"] = "yes"
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            supervisor.tracking_environment(config)

    def test_16dec_profile_renders_footage_rates_and_roles(self):
        config = self.configure(adaface={"enabled": 1}, osnet={"enabled": 1},
                                tracking={"enabled": 1, "local_sample_output": 0,
                                          "uplink_16dec": 1, "fps": 15, "face_crop": 0,
                                          "face_cameras": "cam-001", "face_only_cameras": "cam-001",
                                          "body_cameras": "cam-001", "occupancy_cameras": "cam-002"})
        supervisor.validate(config)
        workers = {spec["name"]: spec for spec in supervisor.render(config, self.run)}
        tracking = workers["cnn"]["tracking"]
        self.assertEqual(tracking["AIBOX_TRACK_WIRE"], "1")
        self.assertEqual(tracking["AIBOX_TRACK_FACE_CROP"], "0")
        self.assertEqual(tracking["AIBOX_TRACK_FACE_ONLY_CAMERAS"], "cam-001")
        self.assertEqual(tracking["AIBOX_TRACK_OCCUPANCY_CAMERAS"], "cam-002")
        self.assertIn("frequency=67", (self.run / "config/cam-001.txt").read_text())
        self.assertIn("frequency=500", (self.run / "config/cam-002.txt").read_text())
        config["tracking"]["occupancy_cameras"] = "cam-001"
        with self.assertRaisesRegex(ValueError, "occupancy_cameras must be separate"):
            supervisor.tracking_environment(config)

    def test_invalid_camera_and_dependencies_rejected(self):
        config = self.configure(adaface={"enabled": 1}, osnet={"enabled": 1},
                                tracking={"enabled": 1, "body_cameras": "cam-005"})
        with self.assertRaisesRegex(ValueError, "body_cameras requires enabled osnet"):
            supervisor.validate({**config, "osnet": {"enabled": "0"}})
        for key, value in (("face_cameras", "cam-999"), ("face_cameras", "cam-005,cam-005"),
                           ("fps", "5"), ("fps", "9")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                supervisor.validate({**config, "tracking": {**config["tracking"], key: value}})
        config["tracking"]["face_cameras"] = "cam-005"
        with self.assertRaisesRegex(ValueError, "in_process"):
            supervisor.validate({**config, "adaface": {"enabled": "1", "mode": "worker"}})
        config["tracking"]["ediffiqa_model"] = "incorrect_rgb_model.bin"
        with self.assertRaisesRegex(ValueError, "ediffiqa_model"):
            supervisor.validate(config)


if __name__ == "__main__":
    unittest.main()
