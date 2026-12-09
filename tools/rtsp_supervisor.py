#!/usr/bin/env python3
"""Start and stop the RTSP workers that belong to one local run."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import urlsplit

from rtsp_config import load_committed_config, load_split_config, read_config_version, read_sections


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt")
AGG = re.compile(r"\[AGG\] camera=(\S+) frame=(\d+).*?cam_total=(\d+)")
SCORE = "[SIGLIP_SCENE_SCORE] "
TERMINAL = {"passed", "stopped", "failed"}
STOP_SECONDS = 25
READY_MARKERS = {"cnn": "[PIPELINE_READY] state=PLAYING",
                 "siglip2": "[SIGLIP_SCENE_TEXT_READY]", "adaface": "[ADAFACE_READY]"}
ADAFACE_DEFAULTS = {
    "model": "data/models/face/adaface_ir50_w8a16_qcs9075_nhwc.bin",
    "binary": "build_unified/aibox_adaface_worker",
    "slots": 14,
    "sample_interval_ms": 200,
    "device_id": 0,
}
ADAFACE_SOCKET_ENV = "AIBOX_ADAFACE_SOCKET"
ADAFACE_SAMPLE_ENV = "AIBOX_ADAFACE_SAMPLE_MS"
ADAFACE_TRACE_ENV = "AIBOX_ADAFACE_TRACE_RESULTS"
ADAFACE_SOCKET_DIRECTORY_PREFIX = "aibox-adaface-"
ADAFACE_SOCKET_NAME = "worker.sock"
ADAFACE_MAX_RETRY_SECONDS = 30


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def adaface_config(config):
    settings = config.get("adaface", {})
    if not isinstance(settings, dict):
        raise ValueError("AdaFace configuration must be a mapping")
    enabled = str(settings.get("enabled", "0")).lower()
    if enabled in ("0", "false"):
        return None
    if enabled not in ("1", "true"):
        raise ValueError("AdaFace enabled must be 0 or 1")
    settings = {**ADAFACE_DEFAULTS, **settings}
    for key in ("slots", "sample_interval_ms", "device_id"):
        try:
            settings[key] = int(str(settings[key]))
        except ValueError:
            raise ValueError(f"AdaFace {key} must be an integer") from None
    if settings["slots"] != 14:
        raise ValueError("AdaFace requires 14 slots")
    if not 1 <= settings["sample_interval_ms"] <= 60_000:
        raise ValueError("AdaFace sample_interval_ms must be between 1 and 60000")
    if not 0 <= settings["device_id"] <= 0xFFFFFFFF:
        raise ValueError("AdaFace device_id must be an unsigned 32-bit integer")
    for key in ("model", "binary"):
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError(f"AdaFace {key} must be a path")
    return {key: settings[key] for key in ADAFACE_DEFAULTS}


def validate(config, allow_empty=False):
    profiles = config["cnn"]["profiles"]
    cnn = config["cnn"]
    if adaface_config(config) and "face" not in cnn:
        raise ValueError("AdaFace requires face detection")
    if "face" in cnn:
        face = cnn["settings"]["face"]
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
        if source.scheme != "rtsp" or not source.hostname or camera["source"] in camera_urls:
            raise ValueError(f"Invalid or repeated RTSP source for {camera_id}")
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
            if (settings["timemux"].get("caps_mode") != "canonical_raw"
                    or str(settings["global"]["batch"]) != "1"):
                raise ValueError(f"CNN to SigLIP2 requires canonical raw TimeMux for {camera_id}")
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
    return {**config, "cameras": cameras}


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
            write_ini(native / filename, {
                "stream": stream,
                "decode": decode,
                "inference": {"algorithm": algorithm, "frequency": settings["global"]["interval_ms"],
                              "thresh": 0.5, "drop_policy": "latest", **row.get("inference", {})},
            })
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
        if frame_sockets:
            workers.insert(0, cnn_worker)
        else:
            workers.append(cnn_worker)
        if settings := adaface_config(config):
            workers.append({"name": "adaface", "expected": [],
                            "argv": [str(ROOT / settings["binary"]), "--model", str(ROOT / settings["model"]),
                                     "--slots", str(settings["slots"]), "--device", str(settings["device_id"])],
                            "sample_interval_ms": settings["sample_interval_ms"]})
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

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "control.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def current_run(directory):
    marker = directory / "current.json"
    if marker.exists():
        return directory / load_json(marker)["run"]
    return None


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
    def __init__(self, run, spec, environment=None):
        self.name = spec["name"]
        self.expected = spec["expected"]
        self.ready = False
        self.last = {}
        self.total = {}
        self.reconnects = 0
        self.disabled = set()
        self.log = run / f"{self.name}.log"
        with self.log.open("ab" if self.name == "adaface" else "wb") as output:
            self.offset = output.tell()
            self.process = subprocess.Popen(spec["argv"], stdin=subprocess.DEVNULL,
                                            stdout=output, stderr=subprocess.STDOUT,
                                            env=environment)
        try:
            self.owner = identity(self.process.pid)
        except (FileNotFoundError, ProcessLookupError):
            code = self.process.wait()
            raise RuntimeError(f"{self.name} exited with {code}; see {self.log}") from None

    def poll(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.name} exited with {self.process.returncode}; see {self.log}")
        if self.name == "adaface" and self.ready:
            return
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
                if self.name == "adaface":
                    continue
                if match := re.search(r"\[(RTSP_INPUT_DISABLED|SIGLIP_SCENE_DISABLED)\] camera=(\S+)", line):
                    self.disabled.add(match[2])
                elif match := re.search(r"\[(RTSP_INPUT_CONNECT|SIGLIP_SCENE_ENABLED)\] camera=(\S+)", line):
                    self.disabled.discard(match[2])
                if "[SIGLIP_SCENE_RECONNECT]" in line or "[RTSP_INPUT_CLOSE]" in line:
                    self.reconnects += 1
                match = AGG.search(line)
                if match and self.name == "cnn":
                    self.record(match[1], int(match[3]))
                elif self.name == "siglip2" and line.startswith(SCORE):
                    score = json.loads(line[len(SCORE):])
                    key = f"{score['camera_id']}/{score['scene']}"
                    self.record(key, (score["stream_epoch"], score["sample_sequence"]))

    def record(self, key, value):
        if key in self.expected and self.total.get(key) != value:
            self.total[key] = value
            self.last[key] = time.monotonic()

    def missing(self, seconds, disabled=frozenset()):
        expiry = time.monotonic() - seconds
        return [key for key in self.expected
                if key.split("/", 1)[0] not in disabled
                and (key not in self.last or self.last[key] < expiry)]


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


def cleanup_adaface(state):
    adaface = state.get("adaface")
    if not adaface or alive(adaface.get("owner")):
        return
    adaface["status"] = "stopped"
    if not adaface.get("socket"):
        return
    path = Path(adaface["socket"])
    directory = path.parent
    if (directory.parent != Path("/tmp") or not directory.name.startswith(ADAFACE_SOCKET_DIRECTORY_PREFIX)
            or path.name != ADAFACE_SOCKET_NAME):
        return
    try:
        info = directory.lstat()
        if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700:
            path.unlink(missing_ok=True)
            directory.rmdir()
    except FileNotFoundError:
        pass
    except OSError as error:
        print(f"AdaFace socket cleanup failed: {error}", file=sys.stderr, flush=True)


def worker_ready(worker, policy, disabled):
    require_frames = policy["verify_seconds"] or (
        worker.name == "siglip2" and not policy.get("foreground")
    )
    return worker.ready and (
        not require_frames or not worker.missing(policy["startup_timeout_seconds"], disabled)
    )


def serve(run, interrupt=None, environment=None):
    specs = load_json(run / "workers.json")
    policy = load_json(run / "policy.json")
    state_file = run / "state.json"
    state = {"status": "starting", "owner": identity(os.getpid()), "workers": []}
    workers = []
    stopping = False
    adaface_spec = next((spec for spec in specs if spec["name"] == "adaface"), None)
    adaface_worker = None
    adaface_socket = None
    adaface_retry_at = 0.0
    adaface_retry_delay = 1.0
    adaface_ready_since = None
    environment = dict(os.environ if environment is None else environment)
    environment.pop(ADAFACE_SOCKET_ENV, None)
    environment.pop(ADAFACE_SAMPLE_ENV, None)
    adaface_trace = environment.pop(ADAFACE_TRACE_ENV, None)
    disabled_file = policy.get("disabled_file")
    disabled_path = Path(disabled_file) if disabled_file else None
    disabled = disabled_cameras(disabled_path)

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    if interrupt is None:
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
    write_json(state_file, state)

    def retry_adaface(error, now):
        nonlocal adaface_retry_at, adaface_retry_delay, adaface_ready_since
        if adaface_ready_since is not None and now - adaface_ready_since >= ADAFACE_MAX_RETRY_SECONDS:
            adaface_retry_delay = 1.0
        adaface_ready_since = None
        adaface_retry_at = now + adaface_retry_delay
        adaface_retry_delay = min(adaface_retry_delay * 2, ADAFACE_MAX_RETRY_SECONDS)
        state["adaface"].update(status="retrying", error=str(error))
        write_json(state_file, state)

    def poll_adaface():
        nonlocal adaface_worker, adaface_ready_since
        if adaface_socket is None:
            return
        now = time.monotonic()
        status = state["adaface"]
        if adaface_worker is None:
            if now < adaface_retry_at:
                return
            if adaface_retry_at:
                status["restarts"] += 1
            argv = adaface_spec["argv"]
            spec = {**adaface_spec, "argv": [argv[0], "--socket", str(adaface_socket), *argv[1:]]}
            try:
                adaface_socket.unlink(missing_ok=True)
                adaface_worker = Worker(run, spec, environment)
            except (OSError, RuntimeError, ValueError) as error:
                retry_adaface(error, now)
            else:
                state["workers"].append(adaface_worker.owner)
                status.update(status="starting", owner=adaface_worker.owner)
                status.pop("error", None)
                write_json(state_file, state)
            return

        try:
            adaface_worker.poll()
        except RuntimeError as error:
            state["workers"].remove(adaface_worker.owner)
            status.pop("owner", None)
            adaface_worker = None
            retry_adaface(error, now)
        except OSError as error:
            if status.get("error") != str(error):
                status["error"] = str(error)
                write_json(state_file, state)
        else:
            if adaface_worker.ready and status["status"] != "ready":
                adaface_ready_since = now
                status.update(status="ready")
                status.pop("error", None)
                write_json(state_file, state)

    def poll_all():
        nonlocal disabled
        if stopping:
            raise InterruptedError
        updated = disabled_cameras(disabled_path, disabled)
        reenabled = disabled - updated
        disabled = updated
        for worker in workers:
            for key in worker.expected:
                if key.split("/", 1)[0] in reenabled:
                    worker.last.pop(key, None)
            worker.poll()
        if interrupt is not None and interrupt():
            raise InterruptedError
        poll_adaface()

    def stale():
        return [key for worker in workers for key in worker.missing(
            policy["cnn_progress_timeout_seconds"] if worker.name == "cnn"
            else policy["scene_progress_timeout_seconds"], disabled)]

    def camera_state():
        return {"disabled_cameras": sorted(disabled),
                "disabled_ack": {worker.name: sorted(worker.disabled & disabled) for worker in workers}}

    def ready(worker):
        poll_all()
        return worker_ready(worker, policy, disabled)

    try:
        if adaface_spec is not None:
            state["adaface"] = {"status": "starting", "restarts": 0}
            try:
                directory = Path(tempfile.mkdtemp(prefix=ADAFACE_SOCKET_DIRECTORY_PREFIX, dir="/tmp"))
            except OSError as error:
                state["adaface"].update(status="unavailable", error=str(error))
            else:
                adaface_socket = directory / ADAFACE_SOCKET_NAME
                state["adaface"]["socket"] = str(adaface_socket)
            write_json(state_file, state)
        for spec in specs:
            if spec["name"] == "adaface":
                continue
            poll_all()
            worker_environment = environment
            if spec["name"] == "cnn" and adaface_socket is not None:
                worker_environment = {**environment, ADAFACE_SOCKET_ENV: str(adaface_socket),
                                      ADAFACE_SAMPLE_ENV: str(adaface_spec["sample_interval_ms"])}
                if adaface_trace is not None:
                    worker_environment[ADAFACE_TRACE_ENV] = adaface_trace
            worker = Worker(run, spec, worker_environment)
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
        if adaface_worker is not None:
            adaface_worker.process.poll()
        cleanup_adaface(state)
        write_json(state_file, state)
    return state["status"]


def preflight(config):
    runtime = config["runtime"]
    profiles = config["cnn"]["profiles"]
    paths = [runtime["cnn_binary"], runtime["plugin_dir"], runtime["ml_modules_dir"],
             config["siglip2"]["image_encoder"], config["siglip2"]["text_encoder"]]
    if any("scenes" in cam for cam in config["cameras"].values()):
        paths.append(runtime["siglip_binary"])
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


def ensure_available(directory):
    if alive(service_owner(directory)):
        raise RuntimeError("A foreground supervisor already owns this pipeline")
    previous = current_run(directory)
    if previous:
        state = snapshot(previous)
        if alive(state.get("owner")) or any(alive(item) for item in state.get("workers", [])):
            raise RuntimeError(f"Existing owned run: {previous}")
        cleanup_adaface(state)


def prepare_run(config, verification=0, foreground=False):
    preflight(config)
    runtime = config["runtime"]
    directory = ROOT / runtime["state_dir"]
    run = Path(tempfile.mkdtemp(prefix="run-", dir=directory))
    specs = render(config, run)
    write_json(run / "workers.json", specs)
    disabled_file = config.get("disabled_file")
    write_json(run / "policy.json", {**runtime, "verify_seconds": verification,
                                     "disabled_file": disabled_file, "foreground": foreground})
    environment = {**os.environ, "AIBOX_DETECTION_NATS_URL": runtime["nats_url"],
                   "GST_ML_MODULES_DIR": str(ROOT / runtime["ml_modules_dir"]),
                   "GST_REGISTRY": str(run / "gst-registry.bin")}
    environment.pop(ADAFACE_SOCKET_ENV, None)
    environment.pop(ADAFACE_SAMPLE_ENV, None)
    if not any(spec["name"] == "adaface" for spec in specs):
        environment.pop(ADAFACE_TRACE_ENV, None)
    if disabled_file:
        environment["AIBOX_PIPELINE_DISABLED_CAMERAS"] = disabled_file
    vendor = ROOT / "runtime_vendor_plugins"
    plugins = [str(ROOT / runtime["plugin_dir"])]
    if vendor.is_dir():
        plugins.insert(0, str(vendor))
    environment["GST_PLUGIN_PATH"] = os.pathsep.join(plugins)
    return run, specs, environment


def start_foreground(path):
    directory = ROOT / read_sections(path)["runtime"]["state_dir"]
    state_file = directory / "service.json"
    owner = identity(os.getpid())
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with control_lock(directory):
        ensure_available(directory)
        write_json(state_file, {"owner": owner, "status": "waiting_config"})
    print("Pipeline waiting for committed camera configuration", flush=True)

    version = None
    pending = None
    inputs = []
    adaface = None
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
        if worker_inputs(desired) == inputs and adaface_config(desired) == adaface:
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
            adaface = adaface_config(config)
            if not inputs:
                write_json(state_file, {"owner": owner, "status": "waiting_config"})
                print("Pipeline waiting for committed camera configuration", flush=True)
                continue
            run, _, environment = prepare_run(config, foreground=True)
            write_json(directory / "current.json", {"run": run.name})
            write_json(state_file, {"owner": owner, "status": "running", "run": run.name})
            print(f"RTSP_RUN={run.relative_to(ROOT)}", flush=True)
            status = serve(run, interrupt=interrupted, environment=environment)
            if status == "failed":
                print(f"Pipeline failed: {snapshot(run).get('error', 'worker shutdown failed')}",
                      file=sys.stderr, flush=True)
                return 1
        final_status = "stopped"
        return 0
    finally:
        write_json(state_file, {"owner": owner, "status": final_status})


def start(config, verification):
    config = runtime_config(config)
    validate(config, allow_empty=bool(config.get("disabled_file")))
    runtime = config["runtime"]
    directory = ROOT / runtime["state_dir"]
    with control_lock(directory):
        ensure_available(directory)
        run, specs, environment = prepare_run(config, verification)
        with (run / "supervisor.log").open("wb") as output:
            supervisor = subprocess.Popen([sys.executable, __file__, "--serve", str(run)],
                                          env=environment, stdin=subprocess.DEVNULL, start_new_session=True,
                                          stdout=output, stderr=subprocess.STDOUT)
        wait_until(lambda: snapshot(run) or supervisor.poll() is not None, 5, "Supervisor did not initialize")
        if not snapshot(run):
            raise RuntimeError(f"Supervisor failed to initialize; see {run / 'supervisor.log'}")
        write_json(directory / "current.json", {"run": run.name})
    print(f"RTSP_RUN={run.relative_to(ROOT)}", flush=True)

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
    with control_lock(directory):
        owner = service_owner(directory)
        if alive(owner):
            signal_owned(owner, signal.SIGTERM)
            wait_until(lambda: not alive(owner), STOP_SECONDS + 8, "Foreground supervisor did not exit")
        run = current_run(directory)
        if run is None:
            print("No owned run")
            return 0
        state = snapshot(run)
        owner = state.get("owner")
        if alive(owner):
            signal_owned(owner, signal.SIGTERM)
            wait_until(lambda: not alive(owner), STOP_SECONDS + 8, "Supervisor did not exit")
        state = snapshot(run)
        forced = stop_workers(state.get("workers", []))
        cleanup_adaface(state)
        if forced:
            state.update(status="failed", forced_pids=forced)
            write_json(run / "state.json", state)
        elif state.get("status") not in TERMINAL:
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
    args = parser.parse_args()
    if args.serve:
        return int(serve(args.serve) == "failed")
    if args.foreground:
        if args.command != "start" or args.config.suffix.lower() == ".json" or args.verify_seconds:
            parser.error("--foreground requires start, a TXT snapshot and no verification window")
        return start_foreground(args.config)
    if args.verify_seconds < 0:
        parser.error("--verify-seconds cannot be negative")
    config = load_json(args.config) if args.config.suffix.lower() == ".json" else load_split_config(args.config)
    if args.command == "stop":
        return stop(config)
    disabled_file = config.get("disabled_file")
    validate(config, allow_empty=args.all_slot_rules or bool(disabled_file and Path(disabled_file).is_file()))
    if args.check:
        print(f"Config valid: {len(config['cameras'])} cameras")
    elif args.print_rules:
        print(rule_fragment(config, all_slots=args.all_slot_rules), end="")
    elif args.command == "start":
        return start(config, args.verify_seconds)
    else:
        parser.error("specify start, stop, --check or --print-rules")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"RTSP: {error}")
