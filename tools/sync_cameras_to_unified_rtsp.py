#!/usr/bin/env python3
"""Sync Data Manager camera URLs into the split unified RTSP snapshot.

The snapshot is keyed by *source*: each of its 12 profiles has a fixed
rtsp_url and the algorithm/scene assignment that belongs to that physical
view. This tool re-points the 12 camera TXT files at the cameras registered
in the Data Manager, matching by URL so the algorithm follows the source
instead of the slot order.

MediaMTX bridge URLs are resolved to their upstream through
``/etc/mediamtx/bridge/cameras.conf`` before the match; the bridge URL itself is
written into the TXT so the pipeline consumes the same stream as the UI preview.
The bridge mapping can also be given with ``--bridge-conf``.

URL matching uses the same 12 sources as the snapshot (or their bridge
upstreams). Sites with different cameras supply a camera table with --map.

Usage (Pipeline root):

    python3 tools/sync_cameras_to_unified_rtsp.py                     # preview
    python3 tools/sync_cameras_to_unified_rtsp.py --apply             # write
    python3 tools/sync_cameras_to_unified_rtsp.py --write-map-template site-cameras.toml
    python3 tools/sync_cameras_to_unified_rtsp.py --map site-cameras.toml --apply

The packaged snapshot covers the lab sources. A site with new sources writes a
camera table (camera_id = profile slot) so every camera keeps the algorithm and
scenes intended for it. Slot definitions come from profile_slots.toml beside
the snapshot, with the packaged definitions as the default for custom snapshots.
"""

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import tomllib
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from rtsp_config import read_sections, section_enabled
from rtsp_supervisor import CONFIG, ROOT, load_split_config, validate

BRIDGE_CONF = Path("/etc/mediamtx/bridge/cameras.conf")
PROFILE_SLOTS = (ROOT / CONFIG).with_name("profile_slots.toml")
CAMERA_IDS = {f"cam-{i:03}" for i in range(1, 13)}


def request(nats_url, subject, body):
    server = urlsplit(nats_url)
    inbox = f"_INBOX.unified_camera_sync.{uuid.uuid4().hex}"
    payload = json.dumps(body).encode()
    with socket.create_connection((server.hostname, server.port or 4222), timeout=5) as sock:
        header = (f'CONNECT {{"verbose":false}}\r\nSUB {inbox} 1\r\n'
                  f"PUB {subject} {inbox} {len(payload)}\r\n")
        sock.sendall(header.encode() + payload + b"\r\n")
        with sock.makefile("rb") as reader:
            while line := reader.readline().split():
                if line[0] == b"PING":
                    sock.sendall(b"PONG\r\n")
                if line[0] == b"MSG":
                    return json.loads(reader.read(int(line[-1])))
    raise RuntimeError(f"No response on {subject}")


def read_bridge_map(path):
    """Return {camera-bridge-name: upstream-url}; the file is root-only 0600.

    The whole directory is 0700 root, so even stat() fails as ubuntu: fall back
    to `sudo -n cat` (the branch's start script already relies on NOPASSWD sudo).
    """
    if not path:
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except PermissionError:
        result = subprocess.run(["sudo", "-n", "cat", str(path)],
                                capture_output=True, text=True, check=False)
        if result.returncode != 0:
            if "No such file" in result.stderr:
                return {}
            raise OSError(f"cannot read {path}: {result.stderr.strip() or 'permission denied'}")
        text = result.stdout
    mapping = {}
    for line in text.splitlines():
        name, separator, upstream = line.partition("\t")
        if separator and name and upstream:
            mapping[name.strip()] = upstream.strip()
    return mapping


def split_camera_url(url):
    try:
        return urlsplit(url)
    except ValueError:
        raise ValueError("Invalid RTSP source URL") from None


def source_label(url):
    source = split_camera_url(url)
    host = source.netloc.rsplit("@", 1)[-1]
    return f"{host}{source.path}"


def upstream_of(url, bridge_map):
    """Resolve a bridge URL to its upstream (None when it is not a bridge)."""
    name = split_camera_url(url).path.rsplit("/", 1)[-1]
    return bridge_map.get(name)


def canonical(url, bridge_map):
    """Source identity: a bridge URL is identified by its upstream.

    The snapshot itself may already hold bridge URLs from an earlier sync, so
    both sides go through this before matching; otherwise the second sync fails
    once the bridge address changes although the upstream is the same.
    """
    return upstream_of(url, bridge_map) or url


def read_profile_slots(snapshot):
    path = snapshot.with_name(PROFILE_SLOTS.name)
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        content = PROFILE_SLOTS.read_text(encoding="utf-8")
    slots = tomllib.loads(content)["profiles"]
    if set(slots) != CAMERA_IDS:
        raise ValueError("Profile slots must contain cam-001..cam-012")
    return slots


def plan_updates(snapshot, config, cameras, bridge_map, mapping=None):
    """Build the TXT changes.

    mapping=None: match each camera to the snapshot profile with the same source
    (URL identity). `mapping` (camera_id -> profile slot) is the explicit table
    for sites whose sources are new: the algorithm/scene of the named profile
    slot is applied to that camera.
    """
    rows = sorted(cameras, key=lambda row: row["camera_id"])
    if (len(rows) != 12 or {row["camera_id"] for row in rows} != CAMERA_IDS
            or any(not row["enabled"] for row in rows)):
        raise ValueError("Expected cam-001 through cam-012, all enabled")

    slots = read_profile_slots(snapshot)
    if mapping is not None:
        if set(mapping) != CAMERA_IDS or set(mapping.values()) != CAMERA_IDS:
            raise ValueError("The camera table must map cam-001..cam-012 onto "
                             "cam-001..cam-012 one-to-one")
        # Camera files already contain the last applied mapping. Resolve the
        # right-hand side against the packaged profiles every time.
        profiles = {cid: slots[slot] for cid, slot in mapping.items()}
    else:
        by_source = {}
        for cid, camera in config["cameras"].items():
            profile = dict(camera)
            # The runtime omits disabled SigLIP2 scenes. Preserve their source
            # assignments when a camera moves to another slot.
            if not section_enabled(config, "siglip2"):
                stream = read_sections(snapshot.parent / "streams" / f"{cid}.txt")
                scenes = stream["inference"].get("scenes", "")
                profile["scenes"] = [name.strip() for name in scenes.split(",") if name.strip()]
            by_source[canonical(camera["source"], bridge_map)] = profile
        if len(by_source) != 12:
            raise ValueError("Snapshot profiles do not resolve to 12 distinct sources")
        profiles = {}
        for row in rows:
            url = row["rtsp_url"]
            source = canonical(url, bridge_map)
            if source not in by_source:
                hint = (" (no bridge mapping for this path)" if "-bridge" in url
                        else f" (snapshot knows {len(by_source)} other sources)")
                raise ValueError(
                    f"{row['camera_id']}: source not in the packaged unified_rtsp snapshot: "
                    f"{source_label(url)}{hint}\n"
                    "The packaged snapshot covers the lab sources only. For a site with new sources\n"
                    "write a camera table (camera_id -> profile slot) and pass it with --map, e.g.:\n"
                    "  python3 tools/sync_cameras_to_unified_rtsp.py --map site-cameras.toml --apply\n"
                    "  python3 tools/sync_cameras_to_unified_rtsp.py --write-map-template site-cameras.toml\n"
                    "The table keeps each camera on the algorithm/scene intended for it.")
            profiles[row["camera_id"]] = by_source[source]

    if len({row["rtsp_url"] for row in rows}) != 12:
        raise ValueError("Expected 12 unique camera URLs (duplicate DB URLs?)")

    expected = {}
    for profile in slots.values():
        kind = "scene" if profile.get("scenes") else profile["cnn"]
        expected[kind] = expected.get(kind, 0) + 1
    # Preserve the legacy PPE/Light/scene order and support other CNN profiles.
    kinds = sorted(expected, key=lambda kind: (kind == "scene", kind != "ppe", kind))
    groups = {kind: [] for kind in kinds}
    changes = {}
    for row in rows:
        cid = row["camera_id"]
        profile = profiles[cid]
        scenes = profile.get("scenes", [])
        kind = "scene" if scenes else profile["cnn"]
        if kind not in groups:
            raise ValueError(f"{cid}: camera profile {kind} has no configured slot")
        groups[kind].append(cid)
        code = config["cnn"]["profiles"][profile["cnn"]]["algorithm"]["algorithm"]["code"]
        file = Path("streams") / f"{cid}.txt"
        text = (snapshot.parent / file).read_text(encoding="utf-8")
        for key, value in (("rtsp_url", row["rtsp_url"]), ("algorithm", code), ("name", row["name"])):
            text, count = re.subn(rf"(?m)^{key}=.*$", lambda _: f"{key}={value}", text)
            if count != 1:
                raise ValueError(f"{file}: expected one {key} entry")
        text = re.sub(r"(?m)^scenes=.*\n?", "", text)
        if scenes:
            text = text.rstrip("\n") + "\nscenes=" + ",".join(scenes) + "\n"
        changes[file] = text
    actual = {kind: len(ids) for kind, ids in groups.items()}
    if actual != expected:
        raise ValueError(f"Camera profiles do not match the configured slots: expected {expected}, got {actual}")
    order = [cid for members in groups.values() for cid in members]
    includes = "".join(f"include=streams/{cid}.txt\n" for cid in order)
    content = snapshot.read_text(encoding="utf-8")
    content, count = re.subn(r"(?m)(?:^include=streams/cam-\d{3}\.txt\n){12}", includes, content)
    if count != 1:
        raise ValueError("Expected one list of 12 stream includes in the unified snapshot")
    changes[Path(snapshot.name)] = content
    return {row["camera_id"]: row["rtsp_url"] for row in rows}, groups, changes


def install_changes(snapshot, changes):
    with tempfile.TemporaryDirectory(prefix="aibox-camera-sync-") as tmp:
        prepared = Path(tmp) / "unified_rtsp"
        shutil.copytree(snapshot.parent, prepared)
        for file, content in changes.items():
            (prepared / file).write_text(content, encoding="utf-8", newline="\n")
        validate(load_split_config(prepared / snapshot.name))
        for file in changes:
            dest = snapshot.parent / file
            temporary = dest.with_suffix(".camera-sync")
            shutil.copyfile(prepared / file, temporary)
            temporary.replace(dest)


def read_camera_map(path):
    table = tomllib.loads(path.read_text(encoding="utf-8")).get("cameras", {})
    return {str(key): str(value) for key, value in table.items()}


def write_map_template(path, cameras):
    lines = ["# Site camera table: camera_id = profile slot (cam-001..cam-012).",
             "# The right-hand side decides the algorithm/scenes; keep one-to-one.",
             "[cameras]"]
    for row in sorted(cameras, key=lambda item: item["camera_id"]):
        name = " ".join(row.get("name", "").splitlines())
        source = source_label(row.get("rtsp_url", ""))
        lines.append(f'"{row["camera_id"]}" = "{row["camera_id"]}"  '
                     f"# {name}  {source}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"camera table template written: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, default=ROOT / CONFIG)
    parser.add_argument("--bridge-conf", type=Path, default=BRIDGE_CONF,
                        help=f"MediaMTX bridge mapping (default: {BRIDGE_CONF})")
    parser.add_argument("--map", type=Path,
                        help="camera table (camera_id = profile slot) for sites with new sources")
    parser.add_argument("--write-map-template", type=Path,
                        help="write a camera table template from the device DB and exit")
    parser.add_argument("--apply", action="store_true", help="Write the previewed TXT changes")
    args = parser.parse_args()
    config = load_split_config(args.snapshot)
    validate(config)
    bridge_map = read_bridge_map(args.bridge_conf)
    cameras = request(config["runtime"]["nats_url"], "rpc.datamgr.camera.list", {})["cameras"]
    if args.write_map_template:
        write_map_template(args.write_map_template, cameras)
        return
    mapping = read_camera_map(args.map) if args.map else None
    urls, groups, changes = plan_updates(args.snapshot, config, cameras, bridge_map, mapping)
    for kind, members in groups.items():
        for cid in members:
            print(f"{kind:5} {cid}.txt  {source_label(urls[cid])}")
    if args.apply:
        install_changes(args.snapshot, changes)
    print("12 stream files and include order written." if args.apply else "Preview only. Use --apply to write.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
