"""Offline validation. Never print biometric data or write a gallery."""
import argparse
import collections
import datetime
import json
import math
from pathlib import Path
import struct


def check(root, native_only=False):
    if not native_only:
        import numpy as np
        from PIL import Image
    counts = collections.Counter()
    tracks = set()
    same_cam = collections.Counter()
    seen = collections.defaultdict(set)
    for kind, model in (("face", "adaface_ir50_w8a16_bgr112_v2"), ("body", "osnet_x1_0_w8a16_rgb_v1")):
        for folder in (root / ("best_" + kind)).glob("*/*/*"):
            if not folder.is_dir():
                continue
            assert not folder.is_symlink() and not folder.name.startswith("."), folder
            assert {p.name for p in folder.iterdir()} == {"sample." + e for e in ("jpg", "npy", "json")}
            row = json.loads((folder / "sample.json").read_bytes())
            assert row["kind"] == kind and row["embedding_model"] == model
            assert row["camera_id"] == folder.parents[1].name
            assert datetime.datetime.fromtimestamp(row["timestamp_ms"]/1000, datetime.timezone.utc).date().isoformat() == folder.parent.name
            assert folder.name == "{session_id}_{track_id}_{frame_id}".format(**row)
            key = (kind, row["camera_id"], row["session_id"], row["track_id"])
            assert key not in tracks, "duplicate track"
            tracks.add(key)
            w, h = row["frame_size"]
            l, t, r, b = row["bbox"]
            assert 0 <= l < r <= w and 0 <= t < b <= h
            q = row["quality"]
            assert all(map(math.isfinite, q.values()))
            if kind == "face":
                assert row["box_person_id"] is None and row["crop_size"] == [112, 112]
                assert q["geometry"] > 0 and q["detection"] >= .5
            else:
                quality = (.4*q["size"]+.2*(q["aspect"]+q["sharpness"]+q["detection"]))*(1-.5*q["occlusion_iou"])
                assert abs(quality-q["body"]) < 1e-6
                if row["box_person_id"]:
                    person = (row["box_run_id"], row["box_person_id"])
                    same_cam[person, row["camera_id"]] += 1
                    seen[person].add(row["camera_id"])
                    counts["assigned"] += 1
            npy = folder / "sample.npy"
            data = npy.read_bytes()
            assert data[:8] == b"\x93NUMPY\x01\x00"
            assert len(data) == 10 + int.from_bytes(data[8:10], "little") + 2048
            assert abs(math.sqrt(sum(x*x for x in struct.unpack("<512f", data[-2048:]))) - 1) < 1e-4
            jpg = folder / "sample.jpg"
            image = jpg.read_bytes()
            assert image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")
            if not native_only:
                vector = np.load(npy, allow_pickle=False)
                assert vector.dtype.str == "<f4" and vector.shape == (512,) and vector.flags.c_contiguous
                with Image.open(jpg) as crop:
                    crop.load()
                    assert crop.format == "JPEG" and list(crop.size) == row["crop_size"]
            counts[kind] += 1
    counts["same_camera_repeated_ids"] = sum(n > 1 for n in same_cam.values())
    counts["multi_camera_ids"] = sum(len(cameras) > 1 for cameras in seen.values())
    assert counts["face"] and counts["body"], "positive samples needed"
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--native-only", action="store_true", help="standard library checks on AIBox")
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.native_only), sort_keys=True))
