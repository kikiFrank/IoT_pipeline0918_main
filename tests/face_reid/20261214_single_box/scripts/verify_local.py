"""165 isolated acceptance only. Does not change the system service or its files."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import threading

from check_samples import check

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
import rtsp_supervisor as supervisor


def decode(camera):
    url = "rtsp://127.0.0.1:18555/cam/" + camera
    try:
        result = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-rtsp_transport", "tcp",
                                 "-threads", "1", "-i", url, "-frames:v", "3", "-vf", "scale=16:16",
                                 "-pix_fmt", "gray", "-f", "rawvideo", "-"], timeout=16,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return camera, len(result.stdout) // 256 if result.returncode == 0 else 0
    except subprocess.TimeoutExpired:
        return camera, 0


def probe(run, cameras, stop):
    path = run / "state.json"
    while not stop.wait(.5):
        if not path.exists():
            continue
        state = supervisor.load_json(path)
        if state["status"] in supervisor.TERMINAL:
            return {}
        if state["status"] == "ready":
            break
    if stop.is_set():
        return {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(decode, cameras))


def monitor(sock, stream, counters):
    while True:
        line = stream.readline()
        if line == b"PING\r\n":
            sock.sendall(b"PONG\r\n")
        elif line == b"PONG\r\n":
            return
        elif line.startswith(b"MSG "):
            _, subject, _, length = line.split()
            data = stream.read(int(length))
            assert stream.read(2) == b"\r\n"
            if subject.endswith(b"best_face"):
                counters["faces"] += 1
            else:
                counters["positions"] += 1
                for row in json.loads(data)["objects"]:
                    if set(row) & {"embedding", "embedding_model", "sample_frame_id", "sample_timestamp_ms", "crop", "face"}:
                        counters["features"] += 1
        elif not line or line.startswith(b"-ERR"):
            raise RuntimeError("NATS subscriber disconnected")


def execute(config, directory, seconds, lease, nats):
    with socket.create_connection(("127.0.0.1", 14222), timeout=4) as sock:
        sock.settimeout(seconds + 180)
        stream = sock.makefile("rb")
        assert stream.readline().startswith(b"INFO ")
        sock.sendall(b'CONNECT {"verbose":false,"pedantic":false}\r\nSUB aibox.pipeline.tracks 1\r\n'
                     b'SUB aibox.pipeline.best_face 2\r\nPING\r\n')
        assert stream.readline() == b"PONG\r\n"
        assert nats.poll() is None
        run, specs, env = supervisor.prepare_run(config, verification=seconds)
        print("run", run, flush=True)
        counters = collections.Counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            wire = pool.submit(monitor, sock, stream, counters)
            stop = threading.Event()
            video = pool.submit(probe, run, list(config["cameras"]), stop)
            try:
                result = supervisor.serve(run, environment=env, lease=lease)
            finally:
                stop.set()
                sock.sendall(b"PING\r\n")
            wire.result(timeout=5)
            frames = video.result(timeout=60)
        state = supervisor.load_json(run/"state.json")
        report = {k: state.get(k) for k in ("status", "error", "stable_seconds", "start", "end", "forced_pids")}
        report.update(wire=dict(counters), decoded=frames)
        print(json.dumps(report), flush=True)
        (directory/"result.json").write_text(json.dumps(report, indent=2))
        assert result == "passed" and not state.get("forced_pids")
        report["samples"] = check(directory/"media", True)
        print("samples", report["samples"], flush=True)
        (directory/"result.json").write_text(json.dumps(report, indent=2))
        assert counters["positions"] and not counters["faces"] and not counters["features"]
        assert len(frames) == 12 and min(frames.values()) == 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=70)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    assert not sys.flags.optimize and ROOT == Path.cwd()
    config = supervisor.runtime_config(supervisor.load_split_config(
        Path("config_snapshots/acceptance/pipeline_unified_rtsp.txt")))
    config["tracking"]["local_sample_output"] = "1"
    runtime = config["runtime"]
    assert runtime["nats_url"] == "nats://127.0.0.1:14222"
    media = config["cnn"]["settings"]["annotated_media"]
    assert media["bind"] == "127.0.0.1" and str(media["port"]) == "18555"
    assert len(config["cameras"]) == 12
    if config.get("disabled_file"):
        assert Path(config["disabled_file"]).resolve().parent == ROOT/"config_snapshots"/"acceptance"
    supervisor.validate(config)
    base = ROOT / "output" / "single-box-1214"
    base.mkdir(exist_ok=True, mode=0o700)
    directory = Path(tempfile.mkdtemp(prefix="trial-", dir=base))
    print("trial", directory, flush=True)
    runtime.update(state_dir=str(directory/"state"), media_dir=str(directory/"media"))
    with socket.socket() as port:
        port.bind(("127.0.0.1", 14222))
    with (directory/"nats.log").open("w") as log, subprocess.Popen(
            ["nats-server", "-a", "127.0.0.1", "-p", "14222"], stdout=log, stderr=log) as broker:
        try:
            time.sleep(.5)
            assert broker.poll() is None
            supervisor.preflight(config)
            if args.preflight_only:
                print("isolated preflight OK")
                return
            with supervisor.ownership_lock(supervisor.ownership_directory()) as lease:
                state = subprocess.run(
                    ["systemctl", "is-active", "aibox-pipeline"], capture_output=True, text=True).stdout.strip()
                if state != "inactive":
                    raise RuntimeError("formal service must be inactive")
                execute(config, directory, args.seconds, lease, broker)
        finally:
            broker.terminate()


if __name__ == "__main__":
    os.umask(0o077)
    main()
