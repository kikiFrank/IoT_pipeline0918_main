#!/usr/bin/env python3
"""Sample an isolated 12-slot IQ9 run while controlling its loopback publishers."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from urllib.request import urlopen


COUNTER = re.compile(r"\[AGG\] camera=(\S+).*?cam_total=(\d+)")
SCORE = "[SIGLIP_SCENE_SCORE] "
MEDIA_BIN = Path("/opt/aibox/bin/mediamtx")
INSTALLED_PIPELINE = Path("/opt/aibox/pipeline")


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def run_process(argv, log, directory):
    with log.open("ab") as output:
        return subprocess.Popen(argv, cwd=directory, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT)


def stop_process(process):
    if process is not None and process.poll() is None:
        process.send_signal(signal.SIGCONT)
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=4)


def reading(run):
    try:
        marker = json.loads((run / "out" / "current.json").read_text())
        current = run / "out" / marker["run"]
        state = json.loads((current / "state.json").read_text())
    except FileNotFoundError:
        return {}
    counters, scenes = {}, {}
    cnn_log = current / "cnn.log"
    scene_log = current / "siglip2.log"
    with ExitStack() as stack:
        if cnn_log.exists():
            for line in stack.enter_context(cnn_log.open(errors="replace")):
                if match := COUNTER.search(line):
                    counters[match[1]] = int(match[2])
        if scene_log.exists():
            for line in stack.enter_context(scene_log.open(errors="replace")):
                if line.startswith(SCORE) and line.endswith("\n"):
                    event = json.loads(line[len(SCORE):])
                    name = f"{event['camera_id']}/{event['scene']}"
                    scenes[name] = scenes.get(name, 0) + 1
    return {"status": state["status"], "stalled": state.get("stalled", []),
            "workers": [worker["pid"] for worker in state.get("workers", [])],
            "cnn": counters, "scene": scenes}


def sample(label, run, publishers):
    state = reading(run)
    fields = {"MemAvailable", "SwapFree"}
    state["memory_kib"] = {key: int(value.split()[0]) for key, value in
                           (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
                           if key in fields}
    state["filesystem"] = subprocess.check_output(["df", "-Pk", str(run)], text=True).splitlines()[-1]
    state["inodes"] = subprocess.check_output(["df", "-Pi", str(run)], text=True).splitlines()[-1]
    resources = {}
    for pid in state.get("workers", []):
        process = Path(f"/proc/{pid}")
        try:
            raw = (process / "stat").read_text().rsplit(")", 1)[1].split()
            memory = {key: int(value.split()[0]) for key, value in
                      (line.split(":", 1) for line in (process / "smaps_rollup").read_text().splitlines()[1:])
                      if key in {"Rss", "Pss", "Anonymous"}}
            resources[pid] = {"cpu_ticks": int(raw[11]) + int(raw[12]), **memory}
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    state["worker_resources"] = resources
    state["publishers_alive"] = sum(proc.poll() is None for proc in publishers.values())
    state["elapsed"] = round(time.monotonic(), 3)
    print(f"{label} {json.dumps(state, sort_keys=True)}", flush=True)
    return state


def wait_for(predicate, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(1)
    return False


def advance(run, initial, slots):
    state = reading(run)
    return bool(slots) and all(
        state.get("cnn", {}).get(slot, 0) > initial.get("cnn", {}).get(slot, 0)
        for slot in slots
    )


def configure(root, source, binaries, camera_ids, nats_port, relay_port, annotation_port):
    for name in ("scripts", "tools"):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for script in (root / "scripts").rglob("*.sh"):
        script.write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
    snapshot = root / "config_snapshots" / "unified_rtsp"
    shutil.copytree(source / "config_snapshots" / "unified_rtsp", snapshot)
    for name in ("data", "runtime_plugins", "plugins", "runtime_vendor_plugins", "runtime_vendor_libs"):
        if (INSTALLED_PIPELINE / name).exists():
            (root / name).symlink_to(INSTALLED_PIPELINE / name, target_is_directory=True)
    (root / "build_unified").mkdir()
    for name in ("aibox_stream_pipeline_demo", "aibox_siglip_scene"):
        shutil.copy2(binaries / name, root / "build_unified" / name)
    entry = snapshot / "pipeline_unified_rtsp.txt"
    config = entry.read_text()
    for prefix, value in {"state_dir": "out", "media_dir": str(root / "media"),
                          "nats_url": f"nats://127.0.0.1:{nats_port}"}.items():
        config, count = re.subn(rf"^{prefix}=.*$", f"{prefix}={value}", config, flags=re.M)
        if count != 1:
            raise RuntimeError(f"Cannot set {prefix} in {entry}")
    config = re.sub(r"^port=8555$", f"port={annotation_port}", config, flags=re.M)
    entry.write_text(config)
    slots = {}
    for slot, camera in enumerate(camera_ids, 1):
        name = f"cam-{slot:03d}"
        stream = snapshot / "streams" / f"{name}.txt"
        config, count = re.subn(r"^rtsp_url=.*$", f"rtsp_url=rtsp://127.0.0.1:{relay_port}/{name}",
                                stream.read_text(), flags=re.M)
        if count != 1:
            raise RuntimeError(f"Cannot set test URL for {name}")
        stream.write_text(config)
        slots[name] = camera
    return entry, slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--binaries", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--camsim-host", required=True)
    parser.add_argument("--phase", choices=("SINGLE", "ALL", "SILENT"), action="append")
    parser.add_argument("--require-recovery", action="store_true")
    parser.add_argument("camera", nargs=12)
    args = parser.parse_args()
    if any(not re.fullmatch(r"cam-\d{3}", camera) for camera in args.camera):
        parser.error("expected 12 camsim camera IDs")
    if len(set(args.camera)) != 12:
        parser.error("expected distinct camsim camera IDs")
    args.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="runtime-board-", dir=args.work_dir.resolve()))
    print(f"RUN={root}", flush=True)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    nats_port, relay_port, annotation_port, api_port = (free_port() for _ in range(4))
    entry, slots = configure(root, args.source.resolve(), args.binaries.resolve(),
                             args.camera, nats_port, relay_port, annotation_port)
    relay = root / "mediamtx.yml"
    relay.write_text(f"""rtspAddress: 127.0.0.1:{relay_port}
rtspTransports: [tcp]
readTimeout: 90s
api: yes
apiAddress: 127.0.0.1:{api_port}
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  all_others:
""")
    publishers = {}

    def publish(slot):
        upstream = f"rtsp://{args.camsim_host}:8556/{slots[slot]}"
        output = f"rtsp://127.0.0.1:{relay_port}/{slot}"
        process = run_process(
            ["ffmpeg", "-nostdin", "-loglevel", "warning", "-rtsp_transport", "tcp",
             "-i", upstream, "-map", "0:v:0", "-c:v", "copy", "-f", "rtsp",
             "-rtsp_transport", "tcp", output],
            root / f"{slot}-bridge.log", root,
        )
        publishers[slot] = process
        processes.callback(stop_process, process)

    def bridge_ready():
        try:
            with urlopen(f"http://127.0.0.1:{api_port}/v3/paths/list", timeout=2) as response:
                paths = json.load(response).get("items", [])
        except (OSError, ValueError):
            return False
        return all(slot in {path["name"] for path in paths if path.get("ready")}
                   for slot in slots)

    def annotations(label, slot):
        decoder = run_process(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-rtsp_transport", "tcp", "-i",
             f"rtsp://127.0.0.1:{annotation_port}/cam/{slot}", "-frames:v", "2", "-f", "null", "-"],
            root / f"{slot}-annotation.log", root,
        )
        try:
            decoded = decoder.wait(timeout=8) == 0
        except subprocess.TimeoutExpired:
            decoded = False
        finally:
            stop_process(decoder)
        print(f"{label} annotation_slot={slot} decoded={decoded}", flush=True)
        return decoded

    def ready():
        state = reading(root)
        return state.get("status") == "ready" and len(state.get("cnn", {})) == len(slots)

    def launch():
        return run_process(["bash", "scripts/start_all/start_rtsp.sh", "--config", str(entry)],
                           root / "start.log", root)

    def stop_pipeline(process):
        teardown = run_process(["bash", "scripts/start_all/stop_rtsp.sh", "--config", str(entry)],
                               root / "stop.log", root)
        try:
            teardown.wait(timeout=40)
        finally:
            stop_process(teardown)
            stop_process(process)

    launcher = None
    with ExitStack() as processes:
        for command, name in (
            ([str(MEDIA_BIN), str(relay)], "mediamtx"),
            (["/usr/sbin/nats-server", "-a", "127.0.0.1", "-p", str(nats_port),
              "-js", "-sd", str(root / "nats")], "nats"),
        ):
            process = run_process(command, root / f"{name}.log", root)
            processes.callback(stop_process, process)
        try:
            for slot in slots:
                publish(slot)
            if not wait_for(bridge_ready, 35):
                sample("BRIDGE_INCOMPLETE", root, publishers)
                return 1
            launcher = launch()
            wait_for(lambda: ready() or launcher.poll() not in (None, 0), 100)
            if not ready():
                sample("BASELINE_INCOMPLETE", root, publishers)
                return 1
            first = sample("STEADY", root, publishers)
            passed = annotations("STEADY", "cam-007")
            recovered = True

            for phase, affected, silent in (
                ("SINGLE", ["cam-004"], False),
                ("ALL", list(slots), False),
                ("SILENT", ["cam-004"], True),
            ):
                if args.phase and phase not in args.phase:
                    continue
                if not recovered:
                    stop_pipeline(launcher)
                    previous = reading(root).get("workers")
                    if not wait_for(bridge_ready, 30):
                        return 1
                    launcher = launch()
                    if not wait_for(lambda: ready() and reading(root).get("workers") != previous, 100):
                        return 1
                    first = sample(f"{phase}_RESTARTED_BASELINE", root, publishers)
                for slot in affected:
                    if silent:
                        publishers[slot].send_signal(signal.SIGSTOP)
                    else:
                        stop_process(publishers[slot])
                waited = wait_for(
                    lambda: (state := reading(root)).get("status") == "failed"
                    or set(affected).issubset(state.get("stalled", [])), 35,
                )
                during = sample(f"{phase}_WAIT", root, publishers)
                healthy = set(slots).difference(affected)
                healthy_progress = not healthy or advance(root, first, healthy)
                print(f"{phase} stall_observed={waited} healthy_advance={healthy_progress}",
                      flush=True)
                if healthy:
                    healthy_progress = annotations(f"{phase}_WAIT", "cam-007") and healthy_progress
                for slot in affected:
                    if silent:
                        if publishers[slot].poll() is None:
                            publishers[slot].send_signal(signal.SIGCONT)
                        else:
                            publish(slot)
                    else:
                        publish(slot)
                if silent and not wait_for(bridge_ready, 5):
                    for slot in affected:
                        stop_process(publishers[slot])
                        publish(slot)
                if not wait_for(bridge_ready, 30):
                    sample(f"{phase}_UPSTREAM_INCOMPLETE", root, publishers)
                    return 1
                recovered = wait_for(lambda: advance(root, during, affected)
                                     and not set(affected).intersection(reading(root).get("stalled", [])), 75)
                first = sample(f"{phase}_RESTORED", root, publishers)
                print(f"{phase} recovered={recovered}", flush=True)
                played = annotations(f"{phase}_RESTORED", "cam-004") if recovered else False
                passed = passed and waited and healthy_progress and recovered and played
            return int(args.require_recovery and not passed)
        finally:
            if launcher is not None:
                stop_pipeline(launcher)


if __name__ == "__main__":
    raise SystemExit(main())
