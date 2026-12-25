#!/usr/bin/env python3
"""Start and stop the RTSP workers that belong to one local run."""

import argparse
import hashlib
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import urlsplit

from rtsp_config import load_committed_config, load_split_config, read_config_version, read_sections, section_enabled


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
AGG = re.compile(r"\[AGG\] camera=(\S+) frame=(\d+).*?cam_total=(\d+)")
SCORE = "[SIGLIP_SCENE_SCORE] "
TERMINAL = {"passed", "stopped", "failed"}
STOP_SECONDS = 25
READY_MARKERS = {"cnn": "[PIPELINE_READY] state=PLAYING",
                 "siglip2": "[SIGLIP_SCENE_TEXT_READY]", "adaface": "[ADAFACE_READY]",
                 "osnet": "[OSNET_READY]"}
EMBEDDING_DEFAULTS = {
    "adaface": {
        "model": "data/models/face/adaface_ir50_w8a16_qcs9075_nhwc.bin",
        "binary": "build_unified/aibox_adaface_worker",
    },
    "osnet": {
        "model": "data/models/reid/osnet_w8a16_qcs9075_nhwc.bin",
        "binary": "build_unified/aibox_osnet_worker",
    },
}
EMBEDDING_SOCKET_NAME = "worker.sock"
MAX_EMBEDDING_RETRY_SECONDS = 30
FIQA_BIN = "ediffiqa_t_w16a16_qcs9075_bgr_nhwc.bin"
FIQA_BGR_SHA256 = "fdc58328d418096e92357823434583ae0ec98f20e98b44360d8323c98dd30148"
TRACKING_KEYS = ("AIBOX_TRACKS_ENABLED", "AIBOX_FACE_CAMERAS", "AIBOX_BODY_CAMERAS",
                 "AIBOX_TRACKER_FPS", "AIBOX_EDIFFIQA_MODEL", "AIBOX_LOCAL_SAMPLE_OUTPUT",
                 "AIBOX_GROUND_CAMERAS", "AIBOX_TRACK_WIRE", "AIBOX_TRACK_FACE_CROP",
                 "AIBOX_TRACK_FACE_ONLY_CAMERAS", "AIBOX_TRACK_OCCUPANCY_CAMERAS")
OSNET_POLICY = {
    "similarity": (float, 0.70, 0, 1),
    "margin": (float, 0.06, 0, 1),
    "uncertain_margin": (float, 0.08, 0, 1),
    "learn_similarity": (float, -1, -1, 1),
    "duplicate_similarity": (float, 0.985, 0, 1),
    "learn_min_quality": (float, 0, 0, 1),
    "track_consistency": (float, 0.80, 0, 1),
    "reconnect_similarity": (float, 0.80, 0, 1),
    "reconnect_margin": (float, 0.06, 0, 1),
    "evidence_policy": (int, 0, 0, 1),
    "single_match_similarity": (float, 0.76, 0, 1),
    "single_min_quality": (float, 0.70, 0, 1),
    "independent_min_observed_ms": (int, 1500, 0, 60000),
    "adaptive_sampling": (int, 0, 0, 1),
    "ground_sync_ms": (int, 160, 40, 300),
    "ground_radius_cm": (int, 65, 20, 120),
    "ground_min_cosine": (float, .50, .30, 1),
    "ground_seed_cosine": (float, .70, .30, 1),
    "ground_appearance_floor": (float, .88, 0, 1),
    "ground_review": (int, 0, 0, 1),
    "gallery_ttl_seconds": (int, 600, 0, 86400),
    "gallery_capacity": (int, 4096, 0, 1000000),
    "max_embeddings_per_identity": (int, 20, 1, 256),
    "max_embeddings_per_track": (int, 5, 1, 256),
    "top_k": (int, 3, 1, 20),
    "embedding_history": (int, 32, 3, 128),
    "max_pending_embeddings": (int, 3, 2, 32),
    "pending_timeout_ms": (int, 5000, 100, 60000),
    "correction_samples": (int, 3, 2, 32),
    "visit_history_seconds": (int, 120, 1, 86400),
    "camera_sample_ms": (int, 350, 1, 60000),
    "pending_sample_ms": (int, 600, 1, 60000),
    "uncertain_sample_ms": (int, 2000, 1, 60000),
    "bound_sample_ms": (int, 5000, 1, 60000),
    "min_body_width": (int, 24, 1, 4096),
    "min_body_height": (int, 60, 1, 4096),
    "min_body_confidence": (float, 0.50, 0, 1),
}
TRACKING_POLICY = {
    "metadata_history": (int, 30, 1, 128),
    "confirm_observations": (int, 5, 1, 120),
    "reconnect_ms": (int, 3000, 100, 60000),
    "face_camera_ms": (int, 200, 1, 60000),
    "face_track_ms": (int, 300, 1, 60000),
    "face_min_height": (int, 40, 0, 4096),
    "face_min_confidence": (float, 0.50, 0, 1),
    "face_side_eye_ratio": (float, 0.10, 0, 1),
    "face_front_eye_ratio": (float, 0.18, 0, 1),
}
RETAIN_PREVIOUS_RUNS = 2
WORKER_LOG_LIMIT = 32 * 1024 * 1024
WORKER_LOG_TAIL = 1024 * 1024


class ExistingRun(RuntimeError):
    pass


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def embedding_config(config, name):
    settings = config.get(name, {})
    if not isinstance(settings, dict):
        raise ValueError(f"{name} configuration must be a mapping")
    enabled = str(settings.get("enabled", "0")).lower()
    if enabled in ("0", "false"):
        return None
    if enabled not in ("1", "true"):
        raise ValueError(f"{name} enabled must be 0 or 1")
    defaults = {**EMBEDDING_DEFAULTS[name], "slots": 14, "sample_interval_ms": 200, "device_id": 0}
    mode = settings.get("mode", "worker") if name == "adaface" else "worker"
    if mode not in ("worker", "in_process"):
        raise ValueError("AdaFace mode must be worker or in_process")
    if mode == "in_process":
        del defaults["slots"]
        del defaults["binary"]
    settings = {**defaults, **settings}
    for key in ("slots", "sample_interval_ms", "device_id") if mode == "worker" else ("sample_interval_ms", "device_id"):
        try:
            settings[key] = int(str(settings[key]))
        except ValueError:
            raise ValueError(f"{name} {key} must be an integer") from None
    if mode == "worker" and settings["slots"] != 14:
        raise ValueError(f"{name} requires 14 slots")
    if not 1 <= settings["sample_interval_ms"] <= 60_000:
        raise ValueError(f"{name} sample_interval_ms must be between 1 and 60000")
    if not 0 <= settings["device_id"] <= 0xFFFFFFFF:
        raise ValueError(f"{name} device_id must be an unsigned 32-bit integer")
    for key in ("model", "binary") if mode == "worker" else ("model",):
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError(f"{name} {key} must be a path")
    result = {key: settings[key] for key in defaults}
    if name == "adaface":
        result["mode"] = mode
    if name == "osnet":
        result.update(numeric_policy("osnet", settings, OSNET_POLICY))
        # Older snapshots can still specify an explicit new-person ceiling.
        if "new_person_ceiling" in settings:
            ceiling = numeric_policy("osnet", settings, {"new_person_ceiling": (float, .70, 0, 1)})
            result["uncertain_margin"] = round(result["similarity"] - ceiling["new_person_ceiling"], 9)
        if not 0 <= result["uncertain_margin"] <= result["similarity"]:
            raise ValueError("osnet uncertain range must lie below similarity")
        if -1 < result["learn_similarity"] < 0:
            raise ValueError("osnet learn_similarity must be -1 or between 0 and 1")
        if max(result["max_pending_embeddings"], result["correction_samples"], 3) > result["embedding_history"]:
            raise ValueError("osnet embedding_history must cover pending, correction and reconnect")
        if result["max_embeddings_per_track"] > result["max_embeddings_per_identity"]:
            raise ValueError("osnet per-track quota must not exceed per-identity quota")
        result["new_person_ceiling"] = round(result["similarity"] - result["uncertain_margin"], 9)
    return result


def numeric_policy(section, settings, schema):
    result = {}
    for key, (kind, default, low, high) in schema.items():
        try:
            value = kind(str(settings.get(key, default)))
        except ValueError:
            raise ValueError(f"{section} {key} must be a number") from None
        if not low <= value <= high:
            raise ValueError(f"{section} {key} must be between {low} and {high}")
        result[key] = value
    return result


def ground_cameras(config):
    profile = config.get("osnet", {}).get("ground_profile", "off")
    if profile == "off":
        return ""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", profile):
        raise ValueError("Invalid ground_profile")
    path = ROOT / CONFIG.parent / "tracking" / (profile + ".txt")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        camera, source, *values = line.split()
        if (not re.fullmatch(r"cam-\d+", camera) or camera in rows or len(values) != 18
                or not all(math.isfinite(float(v)) for v in values)
                or min(map(float, values[:2])) <= 0):
            raise ValueError(f"Invalid calibration for {camera}")
        rows[camera] = (source, values)
    # Camera numbers are reused on other sites. Never transfer a calibration by slot alone.
    active = {k: v["source"] for k, v in config["cameras"].items()
              if k not in config.get("inactive_cameras", ()) and k in rows}
    if len(active) < 2 or any(rows[k][0] != source for k, source in active.items()):
        return ""
    return "\n".join(" ".join([k, *rows[k][1]]) for k in sorted(active))


def tracking_environment(config):
    tracking = config.get("tracking", {})
    local = str(tracking.get("local_sample_output", "0"))
    if local not in ("0", "1"):
        raise ValueError("tracking local_sample_output must be 0 or 1")
    wire = str(tracking.get("uplink_16dec", "0"))
    crop = str(tracking.get("face_crop", "0"))
    if wire not in ("0", "1") or crop not in ("0", "1"):
        raise ValueError("tracking uplink_16dec and face_crop must be 0 or 1")
    if not section_enabled(config, "tracking", "0"):
        if local == "1":
            raise ValueError("tracking local_sample_output requires enabled tracking")
        if wire == "1":
            raise ValueError("tracking uplink_16dec requires enabled tracking")
        return {}
    tracking = config["tracking"]
    fps = str(tracking.get("fps", 8))
    allowed_fps = range(8, 16) if wire == "1" else range(6, 9)
    if not fps.isdecimal() or int(fps) not in allowed_fps:
        raise ValueError("tracking fps must be 8–15 for uplink_16dec or 6–8 otherwise")
    face_policy = numeric_policy("tracking", tracking, TRACKING_POLICY)
    if face_policy["face_front_eye_ratio"] <= face_policy["face_side_eye_ratio"]:
        raise ValueError("tracking face_front_eye_ratio must exceed face_side_eye_ratio")
    environment = {"AIBOX_TRACKS_ENABLED": "1", "AIBOX_TRACKER_FPS": fps}
    environment.update({f"AIBOX_TRACK_{key.upper()}": str(value) for key, value in face_policy.items()})
    if local == "1":
        environment["AIBOX_LOCAL_SAMPLE_OUTPUT"] = "1"
    slots = {**config.get("slot_profiles", {}), **config.get("dormant_cameras", {}), **config["cameras"]}

    def camera_list(field):
        raw = tracking.get(field, "")
        if not isinstance(raw, str):
            raise ValueError(f"tracking {field} must be a comma-separated camera list")
        ids = [item.strip() for item in raw.split(",")] if raw.strip() else []
        if len(ids) != len(set(ids)) or any(camera not in slots or not re.fullmatch(r"cam-\d+", camera)
                                             or not slots[camera].get("cnn") for camera in ids):
            raise ValueError(f"tracking {field} requires distinct configured CNN camera IDs")
        return ids

    if wire == "1":
        closeups = set(camera_list("face_only_cameras"))
        occupancy = set(camera_list("occupancy_cameras"))
        face = set(camera_list("face_cameras"))
        body = set(camera_list("body_cameras"))
        if not closeups <= face or occupancy & (face | body):
            raise ValueError("face_only_cameras must be face cameras and occupancy_cameras must be separate")
        environment.update({
            "AIBOX_TRACK_WIRE": "1",
            "AIBOX_TRACK_FACE_CROP": crop,
            "AIBOX_TRACK_FACE_ONLY_CAMERAS": ",".join(sorted(closeups)),
            "AIBOX_TRACK_OCCUPANCY_CAMERAS": ",".join(sorted(occupancy)),
        })
    for kind in ("face", "body"):
        field = f"{kind}_cameras"
        environment[f"AIBOX_{field.upper()}"] = ",".join(camera_list(field))
    if environment["AIBOX_FACE_CAMERAS"]:
        adaface = embedding_config(config, "adaface")
        if not adaface or adaface["mode"] != "in_process" or "face" not in config["cnn"]:
            raise ValueError("tracking face_cameras requires face detection and in_process AdaFace")
        model = tracking.get("ediffiqa_model", f"data/models/face/{FIQA_BIN}")
        if not isinstance(model, str) or Path(model).name != FIQA_BIN:
            raise ValueError(f"tracking ediffiqa_model requires {FIQA_BIN}")
        environment["AIBOX_EDIFFIQA_MODEL"] = str((ROOT / model).resolve())
    if environment["AIBOX_BODY_CAMERAS"] and not embedding_config(config, "osnet"):
        raise ValueError("tracking body_cameras requires enabled osnet")
    if local == "1" and environment["AIBOX_BODY_CAMERAS"]:
        environment["AIBOX_GROUND_CAMERAS"] = ground_cameras(config)
    return environment


def worker_settings(config):
    return {**{name: embedding_config(config, name) for name in EMBEDDING_DEFAULTS},
            "tracking": tracking_environment(config), "light": section_enabled(config, "light"),
            "face_draw": config["cnn"]["settings"].get("face", {}).get("draw", "mask_white"),
            "face_save_crops": config["cnn"]["settings"].get("face", {}).get("save_crops", "0"),
            "siglip2": section_enabled(config, "siglip2")}


def validate(config, allow_empty=False):
    profiles = config["cnn"]["profiles"]
    cnn = config["cnn"]
    mux = cnn["settings"].get("timemux", {})
    group_size = str(mux.get("max_group_size", 4))
    if not re.fullmatch(r"[0-9]+", group_size) or not 1 <= int(group_size) <= 16:
        raise ValueError("timemux max_group_size must be an integer between 1 and 16")
    if mux.get("caps_mode") == "mixed_raw" and str(mux.get("attach_meta", 1)) not in ("1", "true", "yes"):
        raise ValueError("mixed_raw requires timemux attach_meta=1 for per-camera routing")
    if "htp_device_id" in config["siglip2"] and str(config["siglip2"]["htp_device_id"]) not in ("0", "1"):
        raise ValueError("SigLIP2 htp_device_id must be 0 or 1")
    if embedding_config(config, "adaface") and "face" not in cnn:
        raise ValueError("AdaFace requires face detection")
    embedding_config(config, "osnet")
    tracking_environment(config)
    if "face" in cnn:
        face = cnn["settings"]["face"]
        if str(face.get("save_crops", "0")) not in ("0", "1"):
            raise ValueError("face save_crops must be 0 or 1")
        model = cnn["face"]["model"]
        if (face["model_id"] != model["model_id"] or model["element"] != "qtifaceinfer"
                or str(cnn["settings"]["global"]["batch"]) != "1"
                or str(cnn["settings"]["timemux"]["enabled"]) != "1"):
            raise ValueError("Face requires a qtifaceinfer model and non-batch TimeMux")
    for name, profile in profiles.items():
        following = profile.get("then")
        if following is None:
            continue
        if (following == name or following not in profiles
                or profiles[following].get("then") is not None
                or any(p["algorithm"]["algorithm"]["type"] != "single"
                       for p in (profile, profiles[following]))):
            raise ValueError(f"Invalid serial CNN stages for {name}")
    camera_urls = set()
    for camera_id, camera in config["cameras"].items():
        if not re.fullmatch(r"cam-\d+", camera_id):
            raise ValueError(f"Invalid camera ID: {camera_id}")
        source = urlsplit(camera["source"])
        enabled = camera_id not in config.get("inactive_cameras", ())
        if source.scheme not in ("rtsp", "rtsps") or not source.hostname or (enabled and camera["source"] in camera_urls):
            raise ValueError(f"Invalid or repeated RTSP source for {camera_id}")
        if enabled:
            camera_urls.add(camera["source"])
        if "cnn" not in camera and "scenes" not in camera:
            raise ValueError(f"Missing CNN or SigLIP2 assignment for {camera_id}")
        if "face" in cnn and "cnn" not in camera:
            raise ValueError(f"Face requires a CNN video path for {camera_id}")
        if "cnn" in camera:
            profiles[camera["cnn"]]
        if "scenes" not in camera:
            continue
        if "cnn" in camera:
            settings = config["cnn"]["settings"]
            if (settings["timemux"].get("caps_mode") not in ("canonical_raw", "mixed_raw")
                    or not settings["timemux"].get("group_caps")
                    or str(settings["global"]["batch"]) != "1"):
                raise ValueError(f"CNN to SigLIP2 requires fixed scene group_caps and batch=1 for {camera_id}")
        names = camera["scenes"]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Missing or repeated scene for {camera_id}")
        scenes = [config["siglip2"]["scenes"][name] for name in names]
        roi = scenes[0]["roi_xyxy"]
        if not (len(roi) == 4 and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
            raise ValueError(f"Invalid ROI for {camera_id}")
        for scene in scenes:
            if scene["roi_xyxy"] != roi:
                raise ValueError(f"Scene prompts must share one ROI for {camera_id}")
            for prompt in (scene["positive"], scene["negative"]):
                if not prompt["text"] or len(prompt["input_ids"]) != 64:
                    raise ValueError(f"Invalid SigLIP2 prompt for {camera_id}")
    if not camera_urls and not allow_empty:
        raise ValueError("Configure at least one camera")


def disabled_cameras(path, previous=None):
    if path is None:
        return set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return previous if previous is not None else set()
    return {line.strip() for line in lines if re.fullmatch(r"cam-\d{3}", line.strip())}


def changed_cameras(path, loaded, previous=None):
    if not path or not loaded:
        return set()
    try:
        rows = path.with_name("camera-input-versions.txt").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return previous if previous is not None else {key for key, version in loaded.items() if version}
    except OSError:
        return previous if previous is not None else set(loaded)
    current = dict(line.split(maxsplit=1) for line in rows if len(line.split()) == 2)
    return {key for key, version in loaded.items() if not version or current.get(key) != version}


def runtime_config(config):
    path = config.get("disabled_file")
    disabled = config.get("committed_disabled")
    if disabled is None:
        if not path or not Path(path).is_file():
            return config
        disabled = disabled_cameras(Path(path))
    candidates = {**config["cameras"], **{
        key: camera for key, camera in config.get("dormant_cameras", {}).items()
        if key in disabled
    }}
    # Keep every previously assigned input in its original group across a cold
    # start. Its worker starts pulling only when the camera is enabled.
    cameras = {key: candidates[key] for key in config["camera_order"] if key in candidates}
    loaded = {key: camera.get("input_version", "") for key, camera in cameras.items()}
    return {**config, "cameras": cameras,
            "inactive_cameras": disabled | changed_cameras(Path(path) if path else None, loaded)}


def write_ini(path, sections):
    content = "\n\n".join(
        f"[{name}]\n" + "\n".join(f"{key}={value}" for key, value in settings.items())
        for name, settings in sections.items()
    )
    path.write_text(content + "\n", encoding="utf-8")


def worker_inputs(config):
    return [
        (camera_id, {**camera, "stream": {
            key: value for key, value in camera["stream"].items() if key not in {"enabled", "name"}
        }})
        for camera_id, camera in config["cameras"].items()
    ]


def rule_fragment(config, all_slots=False):
    if not section_enabled(config, "siglip2"):
        return ""
    fragments = []
    scenes = config["siglip2"]["scenes"]
    cameras = config.get("slot_profiles", {}) if all_slots else config["cameras"]
    if all_slots and not cameras:
        raise ValueError("All-slot rules require profile_slots.toml")
    for camera_id, camera in cameras.items():
        for name in camera.get("scenes", []):
            if name == "workstation_organization":
                fragment = ["[workstation_organization_monitor]"]
            else:
                fragment = ["[[siglip2_scene_monitors]]", f'scene = "{name}"']
            fragment += ["enabled = true", f'camera_id = "{camera_id}"']
            fragment.extend(f"{key} = {json.dumps(value)}" for key, value in scenes[name]["rule"].items())
            fragments.append("\n".join(fragment))
    return "\n\n".join(fragments) + "\n"


def render(config, run):
    runtime = config["runtime"]
    cnn = config["cnn"]
    siglip = config["siglip2"]
    native = run / "config"
    native.mkdir()
    workers = []
    cnn_cameras = {cam: row for cam, row in config["cameras"].items() if "cnn" in row}
    frame_sockets = {cam: run / f"{cam}.shm" for cam, row in cnn_cameras.items()
                     if "scenes" in row}
    for path in frame_sockets.values():
        if len(os.fsencode(path)) >= 108:
            raise ValueError(f"Scene socket path exceeds the Unix socket limit: {path}")

    scene_configs = []
    expected_scores = []
    for camera_id, row in config["cameras"].items():
        if "scenes" not in row:
            continue
        pairs = [siglip["scenes"][name] for name in row["scenes"]]
        destination = native / f"{camera_id}.json"
        write_json(destination, {
            "camera_id": camera_id,
            **({"frame_socket": os.path.relpath(frame_sockets[camera_id], native),
                "frame_caps": cnn["settings"]["timemux"]["group_caps"]}
               if camera_id in frame_sockets else {"rtsp_url": row["source"]}),
            "nats_url": runtime["nats_url"],
            "media_dir": str(ROOT / runtime["media_dir"] / "siglip2"),
            **({"htp_device_id": int(siglip["htp_device_id"])} if "htp_device_id" in siglip else {}),
            "roi_xyxy": pairs[0]["roi_xyxy"],
            **{key: os.path.relpath(ROOT / siglip[key], native) for key in ("image_encoder", "text_encoder")},
            "scenes": [
                {"scene": name, **{key: pair[key] for key in ("prompt_version", "positive", "negative")}}
                for name, pair in zip(row["scenes"], pairs)
            ],
        })
        scene_configs.append(destination.name)
        expected_scores.extend(f"{camera_id}/{name}" for name in row["scenes"])
    if scene_configs:
        scene_config = native / "siglip2.json"
        write_json(scene_config, {"camera_configs": scene_configs})
        workers.append({"name": "siglip2", "expected": expected_scores,
                        "argv": [str(ROOT / runtime["siglip_binary"]), str(scene_config)]})

    if cnn_cameras:
        settings = deepcopy(cnn["settings"])
        settings["global"]["enabled_streams"] = len(cnn_cameras)
        artifacts = Path(os.path.relpath(run, ROOT))
        settings["pipeline_output"] = {
            "export_execution_plan": 1, "execution_plan_path": artifacts / "execution_plan.json",
            "export_structure_txt": 1, "structure_txt_path": artifacts / "pipeline_structure.txt",
            "runtime_dot_path": artifacts / "pipeline_runtime.dot",
            "runtime_svg_path": artifacts / "pipeline_runtime.svg",
            "runtime_png_path": artifacts / "pipeline_runtime.png",
        }
        algorithms, models = [], []
        exe_dir = (ROOT / runtime["cnn_binary"]).parent
        profiles = cnn["profiles"]
        primary = sorted({row["cnn"] for row in cnn_cameras.values()})
        for key in primary:
            profile = profiles[key]
            algorithm = deepcopy(profile["algorithm"])
            if following := profile.get("then"):
                second = profiles[following]["algorithm"]
                algorithm["algorithm"].update(type="serial", stage_count=2)
                algorithm["stage.2"] = {
                    **second["stage.1"], "stage_index": 1,
                    "input_source": f"stage:{algorithm['stage.1']['stage_id']}",
                    "input_crop": "full", "class_filter": "",
                }
                algorithm["stage.2.pipeline"] = second["stage.1.pipeline"]
            filename = f"{key}-algorithm.txt"
            write_ini(native / filename, algorithm)
            algorithms.append(filename)
        model_profiles = set(primary) | {profiles[key]["then"] for key in primary if "then" in profiles[key]}
        for key in sorted(model_profiles):
            profile = profiles[key]
            model = f"{key}-model.txt"
            labels = profile["labels"]
            label_file = native / f"{key}-labels.txt"
            if labels and isinstance(labels[0], dict):
                label_file = label_file.with_suffix(".json")
                write_json(label_file, labels)
            else:
                label_file.write_text("\n".join(labels) + "\n", encoding="utf-8")
            model_settings = deepcopy(profile["model"])
            model_header = model_settings["model"]
            model_header["model_path"] = os.path.relpath(ROOT / model_header["model_path"], exe_dir)
            model_header["labels_path"] = os.path.relpath(label_file, exe_dir)
            write_ini(native / model, model_settings)
            models.append(model)

        if "face" in cnn:
            face_model = deepcopy(cnn["face"])
            for key in ("model_path", "config_path"):
                face_model["model"][key] = os.path.relpath(ROOT / face_model["model"][key], exe_dir)
            write_ini(native / "face-model.txt", face_model)
            models.append("face-model.txt")

        streams = []
        tracking = tracking_environment(config)
        wire = tracking.get("AIBOX_TRACK_WIRE") == "1"
        occupancy_cameras = set(tracking.get("AIBOX_TRACK_OCCUPANCY_CAMERAS", "").split(","))
        for camera_id, row in cnn_cameras.items():
            algorithm = cnn["profiles"][row["cnn"]]["algorithm"]["algorithm"]["code"]
            filename = f"{camera_id}.txt"
            stream = {"camera_id": camera_id, "name": camera_id, "enabled": 1,
                      "source_type": "rtsp", "rtsp_url": row["source"], "encoding": "h264",
                      **row.get("stream", {})}
            if camera_id in config.get("dormant_cameras", {}):
                stream["enabled"] = 1
            decode = (cnn["decode"][stream["encoding"]] if "decode" in cnn else {
                "depay": "rtph264depay", "parse": "h264parse", "decoder": "v4l2h264dec",
                "output_caps": "video/x-raw,format=NV12",
            })
            inference = {"algorithm": algorithm, "frequency": settings["global"]["interval_ms"],
                         "thresh": 0.5, "drop_policy": "latest", **row.get("inference", {})}
            if wire:
                inference["frequency"] = (500 if camera_id in occupancy_cameras else
                                          round(1000 / int(tracking["AIBOX_TRACKER_FPS"])))
            write_ini(native / filename, {"stream": stream, "decode": decode, "inference": inference})
            streams.append(filename)
        destination = native / "pipeline.txt"
        write_ini(destination, settings)
        with destination.open("a", encoding="utf-8") as out:
            for section, files in (("streams", streams), ("algorithms", algorithms), ("models", models)):
                out.write(f"\n[{section}]\n" + "".join(f"include={file}\n" for file in files))
        args = [str(ROOT / runtime["cnn_binary"]), "--snapshot", str(destination),
                "--run-forever", "--rtsp-reconnect",
                "--media-dir", str(ROOT / runtime["media_dir"])]
        for camera_id, path in frame_sockets.items():
            args.extend(["--scene-frame-socket", camera_id, str(path)])
        cnn_worker = {"name": "cnn", "expected": list(cnn_cameras), "argv": args}
        if tracking:
            cnn_worker["tracking"] = tracking
        if frame_sockets:
            workers.insert(0, cnn_worker)
        else:
            workers.append(cnn_worker)
        for name in EMBEDDING_DEFAULTS:
            if tracking and not tracking["AIBOX_FACE_CAMERAS" if name == "adaface" else "AIBOX_BODY_CAMERAS"]:
                continue
            if not (settings := embedding_config(config, name)):
                continue
            if name == "adaface" and settings["mode"] == "in_process":
                cnn_worker["adaface_inline"] = {
                    "AIBOX_ADAFACE_INLINE_MODEL": str(ROOT / settings["model"]),
                    "AIBOX_ADAFACE_INLINE_DEVICE": str(settings["device_id"]),
                    "AIBOX_ADAFACE_INLINE_SAMPLE_MS": str(settings["sample_interval_ms"]),
                }
                continue
            workers.append({"name": name, "expected": [],
                            "argv": [str(ROOT / settings["binary"]), "--model", str(ROOT / settings["model"]),
                                     "--slots", str(settings["slots"]), "--device", str(settings["device_id"])],
                            "sample_interval_ms": settings["sample_interval_ms"],
                            "policy": {key: settings[key] for key in (*OSNET_POLICY, "new_person_ceiling")} if name == "osnet" else {}})
    (native / "rule_engine.fragment.toml").write_text(rule_fragment(config), encoding="utf-8")
    return workers


def identity(pid):
    proc = Path(f"/proc/{pid}")
    stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if stat[0] == "Z":
        raise ProcessLookupError(pid)
    return {"pid": pid, "start": stat[19], "exe": os.readlink(proc / "exe").removesuffix(" (deleted)"),
            "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def alive(owner):
    if not owner:
        return False
    try:
        return identity(owner["pid"]) == owner
    except (ProcessLookupError, FileNotFoundError):
        return False


def signal_owned(owner, signum):
    try:
        pidfd = os.pidfd_open(owner["pid"])
        try:
            if alive(owner):
                signal.pidfd_send_signal(pidfd, signum)
        finally:
            os.close(pidfd)
    except (ProcessLookupError, FileNotFoundError):
        pass


@contextmanager
def control_lock(directory):
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "control.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def ownership_directory():
    import pwd

    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    return home / ".local" / "state" / "aibox" / "unified-rtsp-control"


@contextmanager
def ownership_lock(directory, *, wait_seconds=0):
    import fcntl

    with (directory / "owner.lock").open("a") as handle:
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ExistingRun(f"Existing owned run; lock held in {directory}") from None
                time.sleep(0.05)
        yield handle.fileno()


def current_run(directory):
    marker = directory / "current.json"
    if marker.exists():
        return directory / load_json(marker)["run"]
    return None


def prune_previous_runs(directory):
    runs = [
        path for path in directory.iterdir()
        if re.fullmatch(r"run-[a-z0-9_]{8}", path.name) and not path.is_symlink() and path.is_dir()
    ]
    for run in sorted(runs, key=lambda path: path.stat().st_mtime_ns)[:-RETAIN_PREVIOUS_RUNS]:
        shutil.rmtree(run)


def wait_until(action, seconds, error):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = action()
        if result:
            return result
        time.sleep(0.2)
    raise RuntimeError(error)


def snapshot(run):
    path = run / "state.json"
    return load_json(path) if path.exists() else {}


class Worker:
    def __init__(self, run, spec, environment=None, lease=None):
        self.name = spec["name"]
        self.expected = spec["expected"]
        self.ready = False
        self.last = {}
        self.total = {}
        self.positions = {}
        self.recovering = {}
        self.reconnects = 0
        self.disabled = set()
        self.restart_required = set()
        self.log = run / f"{self.name}.log"
        self.log_compaction_available = True
        with self.log.open("ab") as output:
            self.offset = output.tell() if self.name in EMBEDDING_DEFAULTS else 0
            self.process = subprocess.Popen(spec["argv"], stdin=subprocess.DEVNULL,
                                            stdout=output, stderr=subprocess.STDOUT,
                                            env=environment, pass_fds=() if lease is None else (lease,))
        try:
            self.owner = identity(self.process.pid)
        except (FileNotFoundError, ProcessLookupError):
            code = self.process.wait()
            raise RuntimeError(f"{self.name} exited with {code}; see {self.log}") from None

    def poll(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.name} exited with {self.process.returncode}; see {self.log}")
        ready_marker = READY_MARKERS[self.name]
        with self.log.open("rb") as reader:
            reader.seek(self.offset)
            for raw_line in reader:
                if not raw_line.endswith(b"\n"):
                    break
                self.offset += len(raw_line)
                line = raw_line.decode(errors="replace")
                if ready_marker in line:
                    self.ready = True
                if self.name in EMBEDDING_DEFAULTS:
                    continue
                if match := re.search(r"\[(RTSP_INPUT_DISABLED|SIGLIP_SCENE_DISABLED)\] camera=(\S+)", line):
                    self.disabled.add(match[2])
                elif match := re.search(r"\[(RTSP_INPUT_CONNECT|SIGLIP_SCENE_ENABLED)\] camera=(\S+)", line):
                    self.disabled.discard(match[2])
                elif match := re.search(r"\[RTSP_INPUT_QUARANTINED\] camera=(\S+)", line):
                    self.restart_required.add(match[1])
                if "[SIGLIP_SCENE_RECONNECT]" in line or "[RTSP_INPUT_CLOSE]" in line:
                    self.reconnects += 1
                match = AGG.search(line)
                if match and self.name == "cnn":
                    self.record(match[1], int(match[3]))
                elif self.name == "siglip2" and line.startswith(SCORE):
                    score = json.loads(line[len(SCORE):])
                    key = f"{score['camera_id']}/{score['scene']}"
                    self.record(key, (score["stream_epoch"], score["sample_sequence"]),
                                position=score["monotonic_ms"])
        if self.log_compaction_available and self.offset >= WORKER_LOG_LIMIT:
            self.keep_log_tail()

    def keep_log_tail(self):
        with self.log.open("rb") as reader:
            block_size = os.fstatvfs(reader.fileno()).f_frsize
            # Keep the collapsed range strictly before EOF, even with no new writes.
            consumed_prefix = (self.offset - 1) // block_size * block_size
            if consumed_prefix <= 0:
                return
            reader.seek(max(0, self.offset - WORKER_LOG_TAIL))
            if reader.tell():
                reader.readline()
            self.log.with_suffix(".previous.log").write_bytes(reader.read(self.offset - reader.tell()))
        # Collapse a consumed prefix on the same inode. O_APPEND writes keep their
        # place at EOF, and bytes beyond the reader's cursor remain untouched.
        try:
            subprocess.run(["fallocate", "--collapse-range", "--offset", "0", "--length",
                            str(consumed_prefix), str(self.log)], check=True, capture_output=True, text=True)
        except InterruptedError:
            raise
        except (OSError, subprocess.CalledProcessError) as error:
            self.log_compaction_available = False
            print(f"RTSP: log compaction unavailable for {self.name}: {error}", file=sys.stderr, flush=True)
            return
        self.offset -= consumed_prefix

    def record(self, key, value, position=None):
        position = value if position is None else position
        previous = self.positions.get(key)
        if key in self.expected and (previous is None or position > previous):
            self.positions[key] = position
            self.total[key] = value
            self.last[key] = time.monotonic()
            if key in self.recovering:
                self.recovering[key] += 1
                if self.recovering[key] >= 2:
                    del self.recovering[key]

    def missing(self, seconds, disabled=frozenset(), *, confirm_recovery=False):
        expiry = time.monotonic() - seconds
        active = [key for key in self.expected if key.split("/", 1)[0] not in disabled]
        stale = [key for key in active if (key not in self.last or self.last[key] < expiry)]
        if not confirm_recovery:
            return stale
        for key in stale:
            self.recovering[key] = 0
        return [key for key in active if key in self.recovering]


def stop_workers(workers):
    for owner in reversed(workers):
        signal_owned(owner, signal.SIGTERM)
    deadline = time.monotonic() + STOP_SECONDS
    while any(alive(owner) for owner in workers) and time.monotonic() < deadline:
        time.sleep(0.2)
    forced = [owner for owner in workers if alive(owner)]
    for owner in forced:
        signal_owned(owner, signal.SIGKILL)
    if forced:
        wait_until(lambda: not any(alive(owner) for owner in forced), 5, "Owned worker did not exit")
    return [owner["pid"] for owner in forced]


def cleanup_embeddings(state):
    for name in EMBEDDING_DEFAULTS:
        record = state.get(name)
        if not record or alive(record.get("owner")):
            continue
        record["status"] = "stopped"
        if not record.get("socket"):
            continue
        path = Path(record["socket"])
        directory = path.parent
        if (directory.parent != Path("/tmp") or not directory.name.startswith(f"aibox-{name}-")
                or path.name != EMBEDDING_SOCKET_NAME):
            continue
        try:
            info = directory.lstat()
            if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700:
                path.unlink(missing_ok=True)
                directory.rmdir()
        except FileNotFoundError:
            pass
        except OSError as error:
            print(f"{name} socket cleanup failed: {error}", file=sys.stderr, flush=True)


class OptionalEmbedding:
    def __init__(self, run, spec, state, environment, state_file, lease):
        self.lease = lease
        self.name = spec["name"]
        self.run = run
        self.spec = spec
        self.state = state
        self.environment = environment
        self.state_file = state_file
        self.record = state[self.name] = {"status": "starting", "restarts": 0}
        self.worker = None
        self.socket = None
        self.retry_at = 0.0
        self.retry_delay = 1.0
        self.ready_since = None
        try:
            directory = Path(tempfile.mkdtemp(prefix=f"aibox-{self.name}-", dir="/tmp"))
        except OSError as error:
            self.record.update(status="unavailable", error=str(error))
        else:
            self.socket = directory / EMBEDDING_SOCKET_NAME
            self.record["socket"] = str(self.socket)

    def retry(self, error, now):
        if self.ready_since is not None and now - self.ready_since >= MAX_EMBEDDING_RETRY_SECONDS:
            self.retry_delay = 1.0
        self.ready_since = None
        self.retry_at = now + self.retry_delay
        self.retry_delay = min(self.retry_delay * 2, MAX_EMBEDDING_RETRY_SECONDS)
        self.record.update(status="retrying", error=str(error))
        write_json(self.state_file, self.state)

    def poll(self):
        if self.socket is None:
            return
        now = time.monotonic()
        if self.worker is None:
            if now < self.retry_at:
                return
            if self.retry_at:
                self.record["restarts"] += 1
            argv = self.spec["argv"]
            spec = {**self.spec, "argv": [argv[0], "--socket", str(self.socket), *argv[1:]]}
            try:
                self.socket.unlink(missing_ok=True)
                self.worker = Worker(self.run, spec, self.environment, self.lease)
            except (OSError, RuntimeError, ValueError) as error:
                self.retry(error, now)
            else:
                self.state["workers"].append(self.worker.owner)
                self.record.update(status="starting", owner=self.worker.owner)
                self.record.pop("error", None)
                write_json(self.state_file, self.state)
            return

        try:
            self.worker.poll()
        except RuntimeError as error:
            self.state["workers"].remove(self.worker.owner)
            self.record.pop("owner", None)
            self.worker = None
            self.retry(error, now)
        except OSError as error:
            if self.record.get("error") != str(error):
                self.record["error"] = str(error)
                write_json(self.state_file, self.state)
        else:
            if self.worker.ready and self.record["status"] != "ready":
                self.ready_since = now
                self.record["status"] = "ready"
                self.record.pop("error", None)
                write_json(self.state_file, self.state)


def worker_ready(worker, policy, disabled):
    require_frames = policy["verify_seconds"] or (
        worker.name == "siglip2" and not policy.get("foreground")
    )
    return worker.ready and (
        not require_frames or not worker.missing(policy["startup_timeout_seconds"], disabled)
    )


def serve(run, interrupt=None, environment=None, lease=None):
    specs = load_json(run / "workers.json")
    policy = load_json(run / "policy.json")
    state_file = run / "state.json"
    state = {"status": "starting", "owner": identity(os.getpid()), "workers": []}
    workers = []
    stopping = False
    embeddings = []
    environment = dict(os.environ if environment is None else environment)
    for key in TRACKING_KEYS:
        environment.pop(key, None)
    for key in ("MODEL", "DEVICE", "SAMPLE_MS"):
        environment.pop(f"AIBOX_ADAFACE_INLINE_{key}", None)
    cnn_trace = {}
    for name in EMBEDDING_DEFAULTS:
        prefix = f"AIBOX_{name.upper()}"
        environment.pop(f"{prefix}_SOCKET", None)
        environment.pop(f"{prefix}_SAMPLE_MS", None)
        key = f"{prefix}_TRACE_RESULTS"
        if key in environment:
            cnn_trace[key] = environment.pop(key)
    disabled_file = policy.get("disabled_file")
    disabled_path = Path(disabled_file) if disabled_file else None
    loaded = policy.get("input_versions", {})
    administrative = disabled_cameras(disabled_path)
    changed = changed_cameras(disabled_path, loaded)
    disabled = administrative | changed

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    if interrupt is None:
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
    write_json(state_file, state)

    def poll_all():
        nonlocal disabled, changed, administrative
        if stopping:
            raise InterruptedError
        administrative = disabled_cameras(disabled_path, administrative)
        changed = changed_cameras(disabled_path, loaded, changed)
        updated = administrative | changed
        reenabled = disabled - updated
        disabled = updated
        for worker in workers:
            for key in worker.expected:
                if key.split("/", 1)[0] in reenabled:
                    worker.last.pop(key, None)
            worker.poll()
        if interrupt is not None and interrupt():
            raise InterruptedError
        for embedding in embeddings:
            embedding.poll()

    def stale():
        return [key for worker in workers for key in worker.missing(
            policy["cnn_progress_timeout_seconds"] if worker.name == "cnn"
            else policy["scene_progress_timeout_seconds"], disabled,
            confirm_recovery=not policy["verify_seconds"])]

    def camera_state():
        return {"disabled_cameras": sorted(disabled), "pending_input_reload": sorted(changed),
                "restart_required": sorted({key for worker in workers for key in worker.restart_required}),
                "disabled_ack": {worker.name: sorted(worker.disabled & disabled) for worker in workers}}

    def ready(worker):
        poll_all()
        return worker_ready(worker, policy, disabled)

    try:
        for spec in specs:
            if spec["name"] in EMBEDDING_DEFAULTS:
                embeddings.append(OptionalEmbedding(run, spec, state, environment, state_file, lease))
        cnn_environment = environment.copy()
        for embedding in embeddings:
            if embedding.socket is not None:
                prefix = f"AIBOX_{embedding.name.upper()}"
                cnn_environment[f"{prefix}_SOCKET"] = str(embedding.socket)
                cnn_environment[f"{prefix}_SAMPLE_MS"] = str(embedding.spec["sample_interval_ms"])
                for key, value in embedding.spec.get("policy", {}).items():
                    cnn_environment[f"{prefix}_{key.upper()}"] = str(value)
                key = f"{prefix}_TRACE_RESULTS"
                if key in cnn_trace:
                    cnn_environment[key] = cnn_trace[key]
        write_json(state_file, state)
        for spec in specs:
            if spec["name"] in EMBEDDING_DEFAULTS:
                continue
            poll_all()
            worker_environment = ({**cnn_environment, **spec.get("adaface_inline", {}), **spec.get("tracking", {})}
                                  if spec["name"] == "cnn" else environment)
            worker = Worker(run, spec, worker_environment, lease)
            workers.append(worker)
            state["workers"].append(worker.owner)
            write_json(state_file, state)
            try:
                wait_until(lambda: ready(worker), policy["startup_timeout_seconds"],
                           f"{worker.name} readiness timed out")
            except RuntimeError as error:
                raise RuntimeError(f"{error}; missing={worker.missing(policy['startup_timeout_seconds'])}") from error

        poll_all()
        stalled = stale()
        if stalled and policy["verify_seconds"]:
            raise RuntimeError(f"Streams stalled during startup: {', '.join(stalled)}")
        initial = {key: value for worker in workers for key, value in worker.total.items()
                   if key.split("/", 1)[0] not in disabled}
        started = time.monotonic()
        state.update(status="degraded" if stalled else "ready", stalled=stalled, **camera_state())
        write_json(state_file, state)
        while True:
            time.sleep(0.2)
            poll_all()
            stalled = stale()
            reconnects = [worker.name for worker in workers if worker.reconnects]
            elapsed = time.monotonic() - started
            if policy["verify_seconds"]:
                if stalled or reconnects:
                    raise RuntimeError(f"Stability check failed after {elapsed:.1f}s; stalled={stalled}; reconnects={reconnects}")
                if elapsed >= policy["verify_seconds"]:
                    final = {key: value for worker in workers for key, value in worker.total.items()}
                    if any(initial[key] == value for key, value in final.items()):
                        raise RuntimeError("A stream did not advance during the verification window")
                    state.update(status="passed", stable_seconds=round(elapsed, 1), start=initial, end=final)
                    break
            else:
                status = "degraded" if stalled else "ready"
                update = {"status": status, "stalled": stalled, **camera_state()}
                if any(state.get(key) != value for key, value in update.items()):
                    state.update(update)
                    write_json(state_file, state)
    except InterruptedError:
        state["status"] = "stopped"
    except (OSError, RuntimeError, ValueError) as error:
        state.update(status="failed", error=str(error))
    finally:
        try:
            forced = stop_workers(state["workers"])
            if forced:
                state.update(status="failed", forced_pids=forced)
        except (OSError, RuntimeError) as error:
            state.update(status="failed", error=str(error))
        for worker in workers:
            worker.process.poll()
        for embedding in embeddings:
            if embedding.worker is not None:
                embedding.worker.process.poll()
        cleanup_embeddings(state)
        write_json(state_file, state)
    return state["status"]


def preflight(config):
    runtime = config["runtime"]
    profiles = config["cnn"]["profiles"]
    paths = [runtime["cnn_binary"], runtime["plugin_dir"], runtime["ml_modules_dir"]]
    tracking = tracking_environment(config)
    if tracking.get("AIBOX_FACE_CAMERAS"):
        # The RGB and BGR graphs have compatible tensor shapes. A renamed
        # RGB file must not silently change the quality ranking.
        path = Path(tracking["AIBOX_EDIFFIQA_MODEL"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != FIQA_BGR_SHA256:
            raise ValueError(f"eDifFIQA BGR model SHA-256 mismatch: {path}")
        paths.append(embedding_config(config, "adaface")["model"])
    if tracking.get("AIBOX_BODY_CAMERAS"):
        osnet = embedding_config(config, "osnet")
        paths.extend([osnet["model"], osnet["binary"]])
    if any("scenes" in cam for cam in config["cameras"].values()):
        paths.extend([runtime["siglip_binary"], config["siglip2"]["image_encoder"], config["siglip2"]["text_encoder"]])
    paths.extend(profile["model"]["model"]["model_path"] for profile in profiles.values())
    if "face" in config["cnn"]:
        model = config["cnn"]["face"]["model"]
        paths.extend(model[key] for key in ("model_path", "config_path"))
    for path in paths:
        if not (ROOT / path).exists():
            raise FileNotFoundError(path)
    nats = urlsplit(runtime["nats_url"])
    with socket.create_connection((nats.hostname, nats.port or 4222), timeout=3):
        pass
    annotated = config["cnn"]["settings"]["annotated_media"]
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind((annotated["bind"], int(annotated["port"])))
    expected = tomllib.loads(rule_fragment(config))
    if expected:
        pid = int(subprocess.check_output([
            "systemctl", "show", "--property=MainPID", "--value", "aibox-rule_engine.service",
        ], text=True))
        if pid <= 0:
            raise RuntimeError("Rule Engine is not running")
        process = Path(f"/proc/{pid}")
        argv = (process / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        path = Path("/etc/aibox/rule_engine.toml")
        for index, arg in enumerate(argv):
            if arg == "--config" and index + 1 < len(argv):
                path = Path(argv[index + 1])
            elif arg.startswith("--config="):
                path = Path(arg.split("=", 1)[1])
        if not path.is_absolute():
            path = (process / "cwd").resolve() / path
        with path.open("rb") as handle:
            loaded = tomllib.load(handle)
        configured = [loaded.get("workstation_organization_monitor", {}),
                      *loaded.get("siglip2_scene_monitors", [])]
        expected_rules = [expected.get("workstation_organization_monitor", {}),
                          *expected.get("siglip2_scene_monitors", [])]
        for rule in filter(None, expected_rules):
            if not any(all(item.get(key) == value for key, value in rule.items()) for item in configured):
                raise RuntimeError(f"Rule Engine config does not match {rule.get('scene', 'workstation_organization')}"
                                   f" for {rule['camera_id']}; see --print-rules and {path}")


def service_owner(directory):
    service = directory / "service.json"
    return load_json(service).get("owner") if service.exists() else None


def ensure_available(directory, control):
    if alive(service_owner(control)):
        raise ExistingRun("A foreground supervisor already owns this pipeline")
    for previous in {current_run(directory), current_run(control)} - {None}:
        state = snapshot(previous)
        if alive(state.get("owner")) or any(alive(item) for item in state.get("workers", [])):
            raise ExistingRun(f"Existing owned run: {previous}")
        cleanup_embeddings(state)


def publish_run(directory, control, run):
    write_json(control / "current.json", {"run": str(run.resolve())})
    write_json(directory / "current.json", {"run": run.name})


def prepare_run(config, verification=0, foreground=False):
    preflight(config)
    runtime = config["runtime"]
    directory = ROOT / runtime["state_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    prune_previous_runs(directory)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=directory))
    specs = render(config, run)
    write_json(run / "workers.json", specs)
    disabled_file = config.get("disabled_file")
    versions = {key: row.get("input_version", "") for key, row in config["cameras"].items()}
    write_json(run / "policy.json", {**runtime, "verify_seconds": verification,
                                     "disabled_file": disabled_file, "foreground": foreground,
                                     "input_versions": versions})
    environment = {**os.environ, "AIBOX_DETECTION_NATS_URL": runtime["nats_url"],
                   "AIBOX_ALARM_ONLY_SNAPSHOTS": os.getenv("AIBOX_ALARM_ONLY_SNAPSHOTS", "1"),
                   "GST_ML_MODULES_DIR": str(ROOT / runtime["ml_modules_dir"]),
                   "GST_REGISTRY": str(run / "gst-registry.bin")}
    if disabled_file:
        environment["AIBOX_PIPELINE_DISABLED_CAMERAS"] = disabled_file
        loaded = run / "camera-input-versions.txt"
        loaded.write_text("".join(f"{key} {version or '-'}\n" for key, version in versions.items()),
                          encoding="ascii")
        environment["AIBOX_PIPELINE_LOADED_INPUTS"] = str(loaded)
    vendor = ROOT / "runtime_vendor_plugins"
    plugins = [str(ROOT / runtime["plugin_dir"])]
    if vendor.is_dir():
        plugins.insert(0, str(vendor))
    environment["GST_PLUGIN_PATH"] = os.pathsep.join(plugins)
    return run, specs, environment


def start_foreground(path, control, lease):
    directory = ROOT / read_sections(path)["runtime"]["state_dir"]
    state_file = control / "service.json"
    owner = identity(os.getpid())
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    ensure_available(directory, control)
    write_json(state_file, {"owner": owner, "status": "waiting_config"})
    print("Pipeline waiting for committed camera configuration", flush=True)

    version = None
    pending = None
    inputs = []
    embedding_settings = {}
    checked_at = 0

    def interrupted():
        nonlocal checked_at, version, pending
        if stopping:
            return True
        now = time.monotonic()
        if now < checked_at:
            return False
        checked_at = now + 1
        observed = read_config_version(path)
        if observed is None or observed == version:
            return False
        try:
            committed = load_committed_config(path, version)
            if committed is None:
                return False
            observed, desired = committed
            desired = runtime_config(desired)
            validate(desired, allow_empty=True)
        except (OSError, ValueError, KeyError) as error:
            if not inputs:
                raise
            print(f"Camera configuration rejected ({type(error).__name__})", file=sys.stderr, flush=True)
            version = observed
            return False
        version = observed
        if worker_inputs(desired) == inputs and worker_settings(desired) == embedding_settings:
            return False
        pending = desired
        return True

    final_status = "failed"
    try:
        while not stopping:
            if pending is None:
                interrupted()
                if pending is None:
                    time.sleep(0.2)
                    continue
            if stopping:
                break
            config, pending = pending, None
            inputs = worker_inputs(config)
            embedding_settings = worker_settings(config)
            if not inputs:
                write_json(state_file, {"owner": owner, "status": "waiting_config"})
                print("Pipeline waiting for committed camera configuration", flush=True)
                continue
            run, _, environment = prepare_run(config, foreground=True)
            publish_run(directory, control, run)
            write_json(state_file, {"owner": owner, "status": "running", "run": run.name})
            print(f"RTSP_RUN={run.relative_to(ROOT)}", flush=True)
            status = serve(run, interrupt=interrupted, environment=environment, lease=lease)
            if status == "failed":
                print(f"Pipeline failed: {snapshot(run).get('error', 'worker shutdown failed')}",
                      file=sys.stderr, flush=True)
                return 1
        final_status = "stopped"
        return 0
    finally:
        write_json(state_file, {"owner": owner, "status": final_status})


def start(config, verification, foreground=False):
    runtime = config["runtime"]
    directory = ROOT / runtime["state_dir"]
    control = ownership_directory()
    with control_lock(control), ownership_lock(control) as lease:
        ensure_available(directory, control)
        run, specs, environment = prepare_run(config, verification, foreground=foreground)
        publish_run(directory, control, run)
        command = [sys.executable, __file__, "--serve", str(run), "--lease-fd", str(lease)]
        if foreground:
            print(f"RTSP_RUN={os.path.relpath(run, ROOT)}", flush=True)
            write_json(run / "state.json", {
                "status": "starting", "owner": identity(os.getpid()), "workers": [],
            })
            os.set_inheritable(lease, True)
            os.execve(sys.executable, command, environment)
        with (run / "supervisor.log").open("wb") as output:
            supervisor = subprocess.Popen(command, pass_fds=(lease,),
                                          env=environment, stdin=subprocess.DEVNULL, start_new_session=True,
                                          stdout=output, stderr=subprocess.STDOUT)
        wait_until(lambda: snapshot(run) or supervisor.poll() is not None, 5, "Supervisor did not initialize")
        if not snapshot(run):
            raise RuntimeError(f"Supervisor failed to initialize; see {run / 'supervisor.log'}")
    print(f"RTSP_RUN={os.path.relpath(run, ROOT)}", flush=True)

    def result():
        state = snapshot(run)
        if state.get("status") in TERMINAL or (not verification and state.get("status") in {"ready", "degraded"}):
            return state
        if supervisor.poll() is not None:
            raise RuntimeError(f"Supervisor exited; see {run / 'supervisor.log'}")
        return None

    state = wait_until(result, len(specs) * runtime["startup_timeout_seconds"] + verification + STOP_SECONDS + 10,
                       "Supervisor wait expired")
    print(json.dumps(state, indent=2))
    return 0 if state["status"] in {"ready", "degraded", "passed"} else 1


def stop(config):
    directory = ROOT / config["runtime"]["state_dir"]
    control = ownership_directory()
    with control_lock(control):
        owner = service_owner(control)
        if alive(owner):
            signal_owned(owner, signal.SIGTERM)
            wait_until(lambda: not alive(owner), STOP_SECONDS + 8, "Foreground supervisor did not exit")
        run = current_run(control) or current_run(directory)
        if run is None:
            with ownership_lock(control):
                print("No owned run")
                return 0
        state = snapshot(run)
        owner = state.get("owner")
        if alive(owner):
            signal_owned(owner, signal.SIGTERM)
            wait_until(lambda: not alive(owner), STOP_SECONDS + 8, "Supervisor did not exit")
        state = snapshot(run)
        forced = stop_workers(state.get("workers", []))
        # An unrecorded worker may still hold the lease after an interrupted
        # start. In that case report the active lease and preserve its state.
        with ownership_lock(control, wait_seconds=2):
            cleanup_embeddings(state)
            if forced:
                state.update(status="failed", forced_pids=forced)
                write_json(run / "state.json", state)
            elif state and state.get("status") not in TERMINAL:
                state.update(status="stopped")
                write_json(run / "state.json", state)
        print(json.dumps(state, indent=2))
        return int(bool(forced or state.get("forced_pids")))


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop"), nargs="?")
    parser.add_argument("--config", type=Path, default=CONFIG,
                        help=f"TXT snapshot entry or legacy JSON (default: {CONFIG})")
    parser.add_argument("--verify-seconds", type=int, default=0,
                        help="Require all workers to stay healthy for this duration, then stop them")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--print-rules", action="store_true")
    parser.add_argument("--all-slot-rules", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--foreground", action="store_true",
                        help="Keep running under systemd and watch committed camera configuration")
    parser.add_argument("--serve", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--lease-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        if args.lease_fd is not None:
            os.set_inheritable(args.lease_fd, False)
        return int(serve(args.serve, lease=args.lease_fd) not in {"passed", "stopped"})
    if args.foreground:
        if (args.command != "start" or args.config.suffix.lower() == ".json"
                or args.verify_seconds or args.check or args.print_rules):
            parser.error("--foreground requires start, a TXT snapshot and no verification window")
        control = ownership_directory()
        control.mkdir(mode=0o700, parents=True, exist_ok=True)
        with ownership_lock(control) as lease:
            return start_foreground(args.config, control, lease)
    if args.verify_seconds < 0:
        parser.error("--verify-seconds cannot be negative")
    config = load_json(args.config) if args.config.suffix.lower() == ".json" else load_split_config(args.config)
    if args.command == "stop":
        return stop(config)
    if not args.print_rules:
        config = runtime_config(config)
    disabled_file = config.get("disabled_file")
    validate(config, allow_empty=args.all_slot_rules or bool(disabled_file and Path(disabled_file).is_file()))
    if args.check:
        print(f"Config valid: {len(config['cameras'])} cameras")
    elif args.print_rules:
        print(rule_fragment(config, all_slots=args.all_slot_rules), end="")
    elif args.command == "start":
        return start(config, args.verify_seconds, foreground=args.foreground)
    else:
        parser.error("specify start, stop, --check or --print-rules")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExistingRun as error:
        print(f"RTSP: {error}", file=sys.stderr)
        sys.exit(73)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"RTSP: {error}")
